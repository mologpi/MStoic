"""
Prediction heads for various tasks.
"""

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F



class FingerprintPredictionHead(nn.Module):
    """
    Predict molecular fingerprint from spectrum encoding.

    Takes the spectrum encoding and predicts the 7075-dimensional
    triple fingerprint (Morgan + MACCS + KR).
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        fp_dim: int = 7075,
        hidden_dim_mlp: int = 1024,
        dropout: float = 0.1,
    ):
        """
        Args:
            hidden_dim: Input hidden dimension
            fp_dim: Fingerprint output dimension (default 7075 for triple fingerprint)
            hidden_dim_mlp: Hidden dimension in MLP
            dropout: Dropout probability
        """
        super().__init__()
        self.fp_dim = fp_dim

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim_mlp),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim_mlp, fp_dim),
        )

    def forward(self, ms_encoding: torch.Tensor) -> torch.Tensor:
        """
        Predict fingerprint from spectrum encoding.

        Args:
            ms_encoding: Spectrum encoding, shape (B, N, C) or (B, C)

        Returns:
            Fingerprint logits, shape (B, fp_dim)
        """
        # Handle (B, N, C) input
        if ms_encoding.dim() == 3:
            # Pool over peaks (use CLS token at position 0 if available, else mean)
            # Assume CLS token is at position 0
            ms_encoding = ms_encoding[:, 0, :]  # (B, C)

        return self.mlp(ms_encoding)  # (B, fp_dim)


class AtomCountHead(nn.Module):
    """
    Predict atom counts for each peak.

    Uses a multi-layer MLP with dropout and optional lightweight element
    interaction. Output uses Softplus with a positive bias initialization
    to reduce the systematic bias while preserving training stability.

    Design rationale:
    - Softplus is smooth and stable, with natural gradient decay in the
      negative region (unlike STE which caused catastrophic divergence).
    - Softplus(0) = 0.693 introduces a systematic positive bias.
    - By initializing the output bias to 1.5, most elements start in the
      linear region where softplus(x) ≈ x, reducing the effective bias
      from ~0.693 to ~0.31 (mass error ~3.7 Da for C vs ~8.3 Da before).
    - The small output_epsilon (1e-4) is added on top for numerical safety.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_atom_types: int = 6,
        hidden_dim_mlp: int = 256,
        dropout: float = 0.1,
        num_layers: int = 3,
        use_element_interaction: bool = True,
        use_element_cross_attention: bool = False,  # deprecated, kept for compat
        output_epsilon: float = 1e-4,
    ):
        """
        Args:
            hidden_dim: Input hidden dimension
            num_atom_types: Number of atom types
            hidden_dim_mlp: Hidden dimension in MLP hidden layers
            dropout: Dropout probability applied to hidden layers
            num_layers: Total number of linear layers (default 3: 2 hidden + 1 output)
            use_element_interaction: If True, add a lightweight linear mixer
                across elements (residual LayerNorm + Linear) before the output
                activation. This lets each element's prediction attend to others
                (e.g. H/C ratio constraints) with only num_atom_types^2 params.
            use_element_cross_attention: Deprecated. Kept for backward compat.
            output_epsilon: Small floor added to softplus output for numerical
                safety. Default 1e-4.
        """
        super().__init__()
        self.num_atom_types = num_atom_types
        self.use_element_interaction = use_element_interaction
        self.output_epsilon = output_epsilon

        # Trunk: (num_layers-1) hidden layers with ReLU + Dropout
        layers = []
        for i in range(num_layers - 1):
            in_dim = hidden_dim if i == 0 else hidden_dim_mlp
            out_dim = hidden_dim_mlp
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
        self.trunk = nn.Sequential(*layers)

        # Output projection to element space
        in_dim = hidden_dim if num_layers == 1 else hidden_dim_mlp
        self.to_elements = nn.Linear(in_dim, num_atom_types)

        # Initialize bias to positive value so most elements start in the
        # softplus linear region, reducing systematic bias.
        nn.init.constant_(self.to_elements.bias, 1.5)

        # Lightweight element interaction: linear mixer with residual
        if use_element_interaction:
            self.element_mixer = nn.Sequential(
                nn.LayerNorm(num_atom_types),
                nn.Linear(num_atom_types, num_atom_types),
            )
        else:
            self.element_mixer = None

    def forward(self, peak_encodings: torch.Tensor) -> torch.Tensor:
        """
        Predict atom counts for each peak.

        Uses Softplus for the output non-negativity constraint.

        Args:
            peak_encodings: Peak encodings, shape (B, N, C)

        Returns:
            Atom counts (non-negative), shape (B, N, num_atom_types)
        """
        h = self.trunk(peak_encodings)  # (B, N, C) or (B, N, hidden_dim_mlp)
        raw = self.to_elements(h)        # (B, N, num_atom_types)

        if self.element_mixer is not None:
            raw = raw + self.element_mixer(raw)

        counts = F.softplus(raw) + self.output_epsilon
        return counts


def counts_to_class_indices(counts: torch.Tensor, bin_edges: List[int]) -> torch.Tensor:
    """Map integer element counts to class indices given bin edges.

    Args:
        counts: Long tensor of element counts.
        bin_edges: Sorted list of upper bounds (exclusive) for each bin.
            E.g., [1, 2, 3] yields classes:
            0: count < 1
            1: 1 <= count < 2
            2: 2 <= count < 3
            3: count >= 3

    Returns:
        Long tensor of class indices, same shape as ``counts``.
    """
    classes = torch.zeros_like(counts, dtype=torch.long)
    for k, edge in enumerate(bin_edges):
        classes = torch.where(counts >= edge, k + 1, classes)
    return classes


def class_indices_to_counts(class_indices: torch.Tensor, bin_edges: List[int]) -> torch.Tensor:
    """Map class indices back to representative counts.

    The representative count for a bin is its lower bound:
    class 0 -> 0, class 1 -> bin_edges[0], class 2 -> bin_edges[1], ...,
    last class -> bin_edges[-1].

    Args:
        class_indices: Long tensor of class indices.
        bin_edges: Sorted list of bin upper bounds.

    Returns:
        Long tensor of representative counts, same shape as ``class_indices``.
    """
    lower_bounds = [0] + list(bin_edges)
    # Take min to avoid index errors if class_indices == len(bin_edges)+1
    max_idx = len(lower_bounds) - 1
    safe_idx = class_indices.clamp(0, max_idx)
    reps = torch.tensor(lower_bounds, dtype=torch.long, device=class_indices.device)
    return reps[safe_idx]


class RareElementCountHead(nn.Module):
    """Discrete count classifier for rare elements.

    Instead of regressing small, highly imbalanced element counts (e.g.
    S/P/Cl/F/Br/I), this head predicts a discrete class per element such as
    {0, 1, 2, 3+}.  This jointly models presence/absence and coarse count,
    and allows CrossEntropy with class weights to handle extreme imbalance.
    """

    def __init__(
        self,
        input_dim: int,
        rare_elements: List[str],
        rare_element_bins: Dict[str, List[int]],
        hidden_dim_mlp: int = 256,
        dropout: float = 0.1,
    ):
        """
        Args:
            input_dim: Dimension of the input spectrum encoding.
            rare_elements: Ordered list of rare element symbols.
            rare_element_bins: Dict mapping each rare element to its bin edges.
                E.g., {'S': [1, 2, 3], 'F': [1, 2, 3, 4, 5, 6]}.
            hidden_dim_mlp: Hidden dimension of the small MLP.
            dropout: Dropout probability.
        """
        super().__init__()
        self.rare_elements = list(rare_elements)
        self.rare_element_bins = {e: list(rare_element_bins[e]) for e in self.rare_elements}

        # One small MLP per element, outputting logits for its classes.
        # Per-element heads avoid forcing all elements to share the same
        # number of classes and make class weighting straightforward.
        self.heads = nn.ModuleDict({
            e: nn.Sequential(
                nn.Linear(input_dim, hidden_dim_mlp),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim_mlp, len(self.rare_element_bins[e]) + 1),
            )
            for e in self.rare_elements
        })

    def forward(self, encoding: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Return logits dict keyed by element symbol.

        Args:
            encoding: Spectrum encoding, shape (B, input_dim).

        Returns:
            Dict[str, Tensor]: each value has shape (B, num_classes_for_element).
        """
        return {e: self.heads[e](encoding) for e in self.rare_elements}

    def predict_counts(self, logits: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Argmax over logits and map back to representative integer counts."""
        counts = {}
        for e in self.rare_elements:
            class_idx = logits[e].argmax(dim=-1)  # (B,)
            counts[e] = class_indices_to_counts(class_idx, self.rare_element_bins[e])
        return counts


class PrecursorFormulaHead(nn.Module):
    """
    Predict precursor molecular formula (atom counts) from global spectrum encoding.

    Unlike AtomCountHead which predicts per-peak fragment formulas from
    peak-level encodings, this head uses the CLS token (global spectrum
    representation) to predict the precursor's atom counts directly.

    This provides a dedicated supervision path for the precursor formula,
    which is always available (from DB formula fallback) and does not
    depend on fragment tree coverage.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_atom_types: int = 10,
        hidden_dim_mlp: int = 256,
        dropout: float = 0.1,
        num_adducts: int = None,
        adduct_emb_dim: int = 32,
        use_adduct_mass: bool = True,
        adduct_mass_corrections: list = None,
    ):
        super().__init__()
        self.output_epsilon = 1e-4
        self.use_adduct_conditioning = num_adducts is not None

        if self.use_adduct_conditioning:
            from .adduct_conditioner import AdductConditioner
            self.adduct_conditioner = AdductConditioner(
                num_adducts=num_adducts,
                adduct_emb_dim=adduct_emb_dim,
                use_adduct_mass=use_adduct_mass,
                adduct_mass_corrections=adduct_mass_corrections,
            )
            input_dim = hidden_dim + self.adduct_conditioner.output_dim
        else:
            input_dim = hidden_dim

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim_mlp),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim_mlp, num_atom_types),
        )
        # Initialize bias to positive value to reduce softplus bias
        nn.init.constant_(self.mlp[-1].bias, 1.5)

    def forward(self, cls_encoding: torch.Tensor, adduct_index: torch.Tensor = None) -> torch.Tensor:
        """
        Predict precursor atom counts from CLS encoding.

        Args:
            cls_encoding: CLS token encoding, shape (B, C).
            adduct_index: Adduct class indices, shape (B,). Required when
                adduct conditioning is enabled; ignored otherwise.

        Returns:
            Atom counts (non-negative), shape (B, num_atom_types).
        """
        if self.use_adduct_conditioning:
            if adduct_index is None:
                # Inference-time fallback: zero conditioning vector
                condition = torch.zeros(
                    cls_encoding.size(0),
                    self.adduct_conditioner.output_dim,
                    device=cls_encoding.device,
                    dtype=cls_encoding.dtype,
                )
            else:
                condition = self.adduct_conditioner(adduct_index)
            x = torch.cat([cls_encoding, condition], dim=-1)
        else:
            x = cls_encoding

        raw = self.mlp(x)
        return F.softplus(raw) + self.output_epsilon


class PrecursorAdductHead(nn.Module):
    """
    Predict parent ion adduct type from spectrum encoding.

    This is a classification task for predicting the adduct modification
    of the parent ion (e.g., +H, +Na, -H, etc.).

    Note: This is separate from child ion adduct prediction which uses
    fragment tree annotations.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_adducts: int = 11,  # From spectra table
        hidden_dim_mlp: int = 256,
        dropout: float = 0.1,
    ):
        """
        Args:
            hidden_dim: Input hidden dimension
            num_adducts: Number of adduct types (from spectra table)
            hidden_dim_mlp: Hidden dimension in MLP
            dropout: Dropout probability
        """
        super().__init__()
        self.num_adducts = num_adducts

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim_mlp),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim_mlp, num_adducts),
        )

    def forward(self, cls_encoding: torch.Tensor) -> torch.Tensor:
        """
        Predict adduct logits from CLS encoding.

        Args:
            cls_encoding: CLS token encoding, shape (B, C)

        Returns:
            Adduct logits, shape (B, num_adducts)
        """
        return self.mlp(cls_encoding)  # (B, num_adducts)

    def predict(self, cls_encoding: torch.Tensor) -> torch.Tensor:
        """
        Get argmax prediction.

        Returns:
            Adduct indices, shape (B,)
        """
        return self.forward(cls_encoding).argmax(dim=-1)


class AdductPredictionHead(nn.Module):
    """
    Predict adduct type for each peak.

    This is a classification task predicting the adduct modification
    (e.g., +H, +2H, -H, +Na, etc.).
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_adducts: int = 20,
        hidden_dim_mlp: int = 256,
    ):
        """
        Args:
            hidden_dim: Input hidden dimension
            num_adducts: Number of adduct types
            hidden_dim_mlp: Hidden dimension in MLP
        """
        super().__init__()
        self.num_adducts = num_adducts

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim_mlp),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim_mlp, num_adducts),
        )

    def forward(self, peak_encodings: torch.Tensor) -> torch.Tensor:
        """
        Predict adduct logits for each peak.

        Args:
            peak_encodings: Peak encodings, shape (B, N, C)

        Returns:
            Adduct logits, shape (B, N, num_adducts)
        """
        return self.mlp(peak_encodings)

    def predict(self, peak_encodings: torch.Tensor) -> torch.Tensor:
        """
        Get argmax prediction.

        Returns:
            Adduct indices, shape (B, N)
        """
        return self.forward(peak_encodings).argmax(dim=-1)


class ParentRelationHead(nn.Module):
    """
    Predict parent-child relationships between peaks.

    Uses pairwise MLP to predict if peak i is the parent of peak j.
    Computes pairwise scores in chunks to avoid materializing the full
    (B, N, N, 2*C) tensor, which causes OOM for typical N=500, C=256, B=32
    (~30 GB peak memory).
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        hidden_dim_mlp: int = 256,
    ):
        """
        Args:
            hidden_dim: Input hidden dimension
            hidden_dim_mlp: Hidden dimension in pairwise MLP
        """
        super().__init__()
        self.hidden_dim = hidden_dim

        # Pairwise MLP: takes concatenated peak_i and peak_j encodings
        self.pairwise_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim_mlp),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim_mlp, hidden_dim_mlp),
            nn.GELU(),
            nn.Linear(hidden_dim_mlp, 1),
        )

    def _compute_chunk_size(self, B: int, N: int, max_memory_bytes: int = 1_073_741_824) -> int:
        """Compute chunk size to keep intermediate (B, chunk, N, 2*C) tensor under max_memory_bytes."""
        bytes_per_element = 4  # float32
        pair_feature_dim = self.hidden_dim * 2
        bytes_per_chunk_row = B * N * pair_feature_dim * bytes_per_element
        if bytes_per_chunk_row == 0:
            return N
        max_chunk = max(1, int(max_memory_bytes // bytes_per_chunk_row))
        return min(max_chunk, N)

    def forward(self, peak_encodings: torch.Tensor) -> torch.Tensor:
        """
        Predict parent relations for all peak pairs.

        Args:
            peak_encodings: Peak encodings, shape (B, N, C)

        Returns:
            Parent relation logits, shape (B, N, N)
        """
        B, N, C = peak_encodings.shape

        parent_logits = torch.zeros(B, N, N, device=peak_encodings.device, dtype=peak_encodings.dtype)

        chunk_size = self._compute_chunk_size(B, N)

        for i_start in range(0, N, chunk_size):
            i_end = min(i_start + chunk_size, N)
            # enc_i: candidate parent peaks (B, chunk, N, C)
            # unsqueeze(2) creates a view; expand is lazy (no extra memory)
            enc_i = peak_encodings[:, i_start:i_end, :].unsqueeze(2).expand(B, i_end - i_start, N, C)
            enc_j = peak_encodings.unsqueeze(1).expand(B, i_end - i_start, N, C)

            # Only pair_input is materialized: (B, chunk, N, 2*C)
            pair_input = torch.cat([enc_i, enc_j], dim=-1)
            parent_logits[:, i_start:i_end, :] = self.pairwise_mlp(pair_input).squeeze(-1)

        # Mask diagonal (peak cannot be parent of itself)
        # Use -1e9 instead of -inf to avoid NaN in BCEWithLogitsLoss
        diag_mask = torch.eye(N, device=peak_encodings.device).unsqueeze(0).expand(B, -1, -1)
        parent_logits = parent_logits.masked_fill(diag_mask.bool(), -1e9)

        return parent_logits


class FragmentTreeHead(nn.Module):
    """
    Combined head for fragment tree prediction.

    Predicts:
    - Atom counts for each peak
    - Child ion adduct type for each peak (from fragment tree annotations)
    - Parent relations between peaks

    Note: PrecursorAdductHead predicts the parent ion adduct (spectrum-level),
    while this head predicts child ion adducts (peak-level, from fragment tree).
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_atom_types: int = 6,
        num_adducts: int = 11,  # From fragment tree adducts
        hidden_dim_mlp: int = 256,
        dropout: float = 0.1,
    ):
        """
        Args:
            hidden_dim: Input hidden dimension
            num_atom_types: Number of atom types
            num_adducts: Number of adduct types (from fragment tree)
            hidden_dim_mlp: Hidden dimension in prediction heads
            dropout: Dropout probability for AtomCountHead
        """
        super().__init__()

        self.atom_count_head = AtomCountHead(
            hidden_dim=hidden_dim,
            num_atom_types=num_atom_types,
            hidden_dim_mlp=hidden_dim_mlp,
            dropout=dropout,
        )

        # Child ion adduct prediction head
        self.adduct_head = AdductPredictionHead(
            hidden_dim=hidden_dim,
            num_adducts=num_adducts,
            hidden_dim_mlp=hidden_dim_mlp,
        )

        self.parent_relation_head = ParentRelationHead(
            hidden_dim=hidden_dim,
            hidden_dim_mlp=hidden_dim_mlp,
        )

    def forward(self, peak_encodings: torch.Tensor) -> dict:
        """
        Predict all fragment tree components.

        Args:
            peak_encodings: Peak encodings, shape (B, N, C)

        Returns:
            Dictionary with predictions:
            - 'atom_counts': (B, N, num_atom_types)
            - 'adduct_logits': (B, N, num_adducts)
            - 'parent_probs': (B, N, N)
        """
        return {
            'atom_counts': self.atom_count_head(peak_encodings),
            'adduct_logits': self.adduct_head(peak_encodings),
            'parent_probs': self.parent_relation_head(peak_encodings),
        }