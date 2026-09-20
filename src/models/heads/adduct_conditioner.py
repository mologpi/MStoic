"""Adduct conditioning utilities for prediction heads."""

import torch
import torch.nn as nn


class AdductConditioner(nn.Module):
    """
    Produce a fixed-size conditioning vector from a precursor adduct class index.

    The output concatenates:
    - a learnable embedding of the adduct class;
    - an MLP projection of the known adduct mass correction (in Da).

    This lets formula heads explicitly know "which adduct" and "how much mass
    to subtract" without having to re-learn these constants from data.
    """

    def __init__(
        self,
        num_adducts: int,
        adduct_emb_dim: int = 32,
        use_adduct_mass: bool = True,
        mass_emb_dim: int = 8,
        adduct_mass_corrections: list = None,
    ):
        """
        Args:
            num_adducts: Number of spectra-table adduct types (including Unknown).
            adduct_emb_dim: Dimension of the learnable adduct embedding.
            use_adduct_mass: Whether to include the adduct mass correction scalar.
            mass_emb_dim: Projection dimension for the mass correction scalar.
            adduct_mass_corrections: List of mass corrections (Da) per adduct class,
                aligned with the adduct class index. If None, all corrections are 0.
        """
        super().__init__()
        self.num_adducts = num_adducts
        self.adduct_emb_dim = adduct_emb_dim
        self.use_adduct_mass = use_adduct_mass

        self.adduct_embed = nn.Embedding(num_adducts, adduct_emb_dim)

        if use_adduct_mass:
            self.mass_proj = nn.Sequential(
                nn.Linear(1, mass_emb_dim),
                nn.GELU(),
            )
            if adduct_mass_corrections is not None:
                assert len(adduct_mass_corrections) == num_adducts, (
                    f"adduct_mass_corrections length ({len(adduct_mass_corrections)}) "
                    f"must match num_adducts ({num_adducts})"
                )
                corrections = adduct_mass_corrections
            else:
                corrections = [0.0] * num_adducts
            self.register_buffer(
                'mass_corrections',
                torch.tensor(corrections, dtype=torch.float32),
            )
            self.output_dim = adduct_emb_dim + mass_emb_dim
        else:
            self.output_dim = adduct_emb_dim

    def forward(self, adduct_index: torch.Tensor) -> torch.Tensor:
        """
        Args:
            adduct_index: Adduct class indices, shape (B,).

        Returns:
            Conditioning vector, shape (B, output_dim).
        """
        emb = self.adduct_embed(adduct_index)  # (B, adduct_emb_dim)
        if not self.use_adduct_mass:
            return emb

        masses = self.mass_corrections[adduct_index].unsqueeze(-1)  # (B, 1)
        mass_emb = self.mass_proj(masses)  # (B, mass_emb_dim)
        return torch.cat([emb, mass_emb], dim=-1)  # (B, output_dim)
