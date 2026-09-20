"""
Peaks encoder: combines all peak embedding components.

This module handles:
1. m/z absolute embedding (log soft binning + Fourier features)
2. m/z relative delta embedding (pairwise differences + Fourier + MLP + pooling)
3. Intensity embedding (normalized + MLP)
4. Condition embeddings (collision energy, ion mode, adduct, precursor mask)
"""

import torch
import torch.nn as nn
import math

from .fourier_features import FourierFeatures
from .soft_binning import LogSoftBin
from .delta_embedding import DeltaEmbedding


class PeaksEncoder(nn.Module):
    """
    Encode mass spectrometry peaks into embeddings.

    Takes peak information (m/z, intensity) and condition features
    (collision energy, ion mode, adduct, precursor mask) and produces
    peak embeddings suitable for transformer encoding.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_soft_bins: int = 256,
        mz_min: float = 50.0,
        mz_max: float = 2000.0,
        soft_bin_sigma: float = 0.1,
        num_fourier_freqs: int = 16,
        num_ion_modes: int = 2,
        num_adducts: int = 20,  # including unknown
        dropout: float = 0.1,
    ):
        """
        Args:
            hidden_dim: Hidden dimension for all embeddings
            num_soft_bins: Number of soft bin centers for m/z
            mz_min: Minimum m/z value
            mz_max: Maximum m/z value
            soft_bin_sigma: Sigma for soft binning Gaussian
            num_fourier_freqs: Number of Fourier frequencies
            num_ion_modes: Number of ion modes (2 for positive/negative)
            num_adducts: Number of adduct types (including unknown)
            dropout: Dropout probability
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_soft_bins = num_soft_bins

        # 1. m/z absolute embedding components
        self.soft_binning = LogSoftBin(
            num_bins=num_soft_bins,
            mz_min=mz_min,
            mz_max=mz_max,
            sigma=soft_bin_sigma,
            learned_bins=False,
        )
        self.fourier = FourierFeatures(num_frequencies=num_fourier_freqs, include_sign=False)

        # Bin embeddings for soft assignment weighted sum
        # Note: Linear stores weight as (out_features, in_features)
        bin_embed_dim = num_fourier_freqs * 2
        self.bin_embeddings = nn.Linear(num_soft_bins, bin_embed_dim, bias=False)

        # m/z absolute embedding: Fourier features
        self.mz_abs_mlp = nn.Sequential(
            nn.Linear(bin_embed_dim + num_fourier_freqs * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 2. m/z delta embedding
        self.delta_embedding = DeltaEmbedding(
            hidden_dim=hidden_dim,
            num_frequencies=num_fourier_freqs,
            aggregation='max',
        )

        # 3. Intensity embedding
        self.intensity_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # 4. Collision energy embedding
        # Input: [ce_value, is_nce_flag] — distinguishes Normal CE vs NCE mode
        self.collision_energy_mlp = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Learnable default embedding for unknown/missing collision energy
        self.unknown_ce_embed = nn.Parameter(torch.zeros(1, hidden_dim))

        # 5. Ion mode embedding (positive/negative)
        self.ion_mode_emb = nn.Embedding(num_ion_modes, hidden_dim)

        # 6. Adduct embedding
        self.adduct_emb = nn.Embedding(num_adducts, hidden_dim)

        # 7. Precursor mask: single learned vector
        self.precursor_token = nn.Parameter(torch.randn(1, hidden_dim))

        # Learnable CLS token
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim))

    def forward(
        self,
        mz: torch.Tensor,
        intensity: torch.Tensor,
        collision_energy: torch.Tensor = None,
        is_nce: torch.Tensor = None,
        ion_mode: torch.Tensor = None,
        adduct: torch.Tensor = None,
        precursor_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Encode peaks into embeddings.

        Args:
            mz: m/z values, shape (B, N)
            intensity: Peak intensities, shape (B, N)
            collision_energy: Collision energy value, shape (B,) or (B, 1)
            is_nce: NCE flag (0=Normal CE, 1=NCE mode), shape (B,) or (B, 1)
            ion_mode: Ion mode (0=negative, 1=positive), shape (B,)
            adduct: Adduct type index, shape (B,)
            precursor_mask: Binary mask marking precursor peak, shape (B, N)

        Returns:
            Peak embeddings with CLS, shape (B, N+1, hidden_dim)
        """
        B, N = mz.shape

        # ========== 1. m/z absolute embedding ==========
        # Soft binning weights
        soft_weights = self.soft_binning(mz)  # (B, N, num_bins)

        # Fourier features of log(m/z) - clamp to avoid log of zero/negative
        log_mz = torch.log(mz.clamp(min=1e-6))
        fourier_feat = self.fourier(log_mz)  # (B, N, num_fourier_freqs * 2)

        # Weighted sum of bin embeddings using einsum for proper broadcasting
        # soft_weights: (B, N, num_bins), bin_embeddings.weight: (out_features, in_features) = (bin_embed_dim, num_bins)
        # Result: (B, N, bin_embed_dim)
        bin_emb = torch.einsum('bnk,ok->bno', soft_weights, self.bin_embeddings.weight)

        # Concatenate and project
        mz_abs = torch.cat([bin_emb, fourier_feat], dim=-1)  # (B, N, bin_embed_dim + fourier_dim)
        mz_abs = self.mz_abs_mlp(mz_abs)  # (B, N, hidden_dim)

        # ========== 2. m/z delta embedding ==========
        delta_emb = self.delta_embedding(mz)  # (B, N, hidden_dim)

        # ========== 3. Intensity embedding ==========
        # Intensity is already normalized in dataset __getitem__ (base_peak or tic).
        # We directly embed it without additional z-score normalization,
        # which is inappropriate for mass spectrometry (distorts relative peak heights).
        intensity_emb = self.intensity_mlp(intensity.unsqueeze(-1))  # (B, N, hidden_dim)

        # ========== 4. Combine peak features ==========
        # Design choice: independent projection + element-wise addition (not concat).
        # Rationale: the three features (mz absolute, mz relative delta, intensity)
        # describe different facets of the SAME peak. They are semantically orthogonal
        # and should occupy the same latent space, not be forced into early interaction.
        # Cross-feature interactions are better learned by Transformer self-attention
        # in the global peak-peak context, not at the embedding layer.
        peak_emb = mz_abs + delta_emb + intensity_emb  # (B, N, hidden_dim)

        # ========== 5. Collision energy (applied to all peaks) ==========
        if collision_energy is not None:
            if collision_energy.dim() == 1:
                collision_energy = collision_energy.unsqueeze(-1)
            # Concatenate CE value with is_nce flag: (B, 1) + (B, 1) -> (B, 2)
            if is_nce is not None:
                if is_nce.dim() == 1:
                    is_nce = is_nce.unsqueeze(-1)
                ce_input = torch.cat([collision_energy, is_nce], dim=-1)  # (B, 2)
            else:
                # Backward compatibility: if is_nce not provided, pad with zeros
                ce_input = torch.cat([
                    collision_energy,
                    torch.zeros_like(collision_energy)
                ], dim=-1)  # (B, 2)
            # (B, 2)
            ce_emb = self.collision_energy_mlp(ce_input)  # (B, hidden_dim)
            # For samples marked as unknown (sentinel value < 0), use learnable default
            unknown_mask = (collision_energy.squeeze(-1) < 0).unsqueeze(-1)  # (B, 1)
            if unknown_mask.any():
                default_emb = self.unknown_ce_embed.expand(B, -1)  # (B, hidden_dim)
                ce_emb = torch.where(unknown_mask, default_emb, ce_emb)
            peak_emb = peak_emb + ce_emb.unsqueeze(1)  # Broadcasting
        else:
            # All samples are unconditional: use learnable default embedding
            peak_emb = peak_emb + self.unknown_ce_embed.expand(B, -1).unsqueeze(1)

        # ========== 6. Ion mode (applied to all peaks) ==========
        if ion_mode is not None:
            ion_emb = self.ion_mode_emb(ion_mode)  # (B, hidden_dim)
            peak_emb = peak_emb + ion_emb.unsqueeze(1)

        # ========== 7. Adduct (applied to precursor peak only) ==========
        if adduct is not None and precursor_mask is not None:
            adduct_emb = self.adduct_emb(adduct)  # (B, hidden_dim)
            # Apply only to precursor peaks
            peak_emb = peak_emb + adduct_emb.unsqueeze(1) * precursor_mask.unsqueeze(-1)

        # ========== 8. Precursor marker (applied to precursor peak only) ==========
        if precursor_mask is not None:
            peak_emb = peak_emb + self.precursor_token * precursor_mask.unsqueeze(-1)

        # ========== 9. Add CLS token ==========
        cls_emb = self.cls_token.expand(B, -1, -1)  # (B, 1, hidden_dim)
        peak_emb = torch.cat([cls_emb, peak_emb], dim=1)  # (B, N+1, hidden_dim)

        return peak_emb


class PeaksEncoderSimple(nn.Module):
    """
    Simplified peaks encoder without optional conditions.

    Useful for quick testing without needing all condition features.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_soft_bins: int = 256,
        mz_min: float = 50.0,
        mz_max: float = 2000.0,
        soft_bin_sigma: float = 0.1,
        num_fourier_freqs: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.peaks_encoder = PeaksEncoder(
            hidden_dim=hidden_dim,
            num_soft_bins=num_soft_bins,
            mz_min=mz_min,
            mz_max=mz_max,
            soft_bin_sigma=soft_bin_sigma,
            num_fourier_freqs=num_fourier_freqs,
            num_ion_modes=2,
            num_adducts=20,
            dropout=dropout,
        )

    def forward(
        self,
        mz: torch.Tensor,
        intensity: torch.Tensor,
        collision_energy: torch.Tensor = None,
        is_nce: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Encode peaks with minimal required inputs.

        Args:
            mz: m/z values, shape (B, N)
            intensity: Peak intensities, shape (B, N)
            collision_energy: Optional collision energy, shape (B,) or (B, 1)
            is_nce: NCE flag (0=Normal CE, 1=NCE mode), shape (B,) or (B, 1)

        Returns:
            Peak embeddings with CLS, shape (B, N+1, hidden_dim)
        """
        # Create default masks
        B, N = mz.shape
        ion_mode = torch.zeros(B, dtype=torch.long, device=mz.device)
        adduct = torch.zeros(B, dtype=torch.long, device=mz.device)
        # Default: no precursor marked. Callers should pass explicit precursor_mask
        # if precursor identification is needed (e.g. for adduct conditioning).
        # Marking peak 0 as precursor was incorrect because peaks are sorted by m/z
        # ascending, so index 0 is the lowest m/z peak, not the precursor.
        precursor_mask = torch.zeros(B, N, device=mz.device)

        return self.peaks_encoder(
            mz=mz,
            intensity=intensity,
            collision_energy=collision_energy,
            is_nce=is_nce,
            ion_mode=ion_mode,
            adduct=adduct,
            precursor_mask=precursor_mask,
        )