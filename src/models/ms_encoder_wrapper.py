"""
MS Encoder wrapper: combines all components into a complete model.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple

from .ms_encoder.peaks_encoder import PeaksEncoder, PeaksEncoderSimple
from .ms_encoder.transformer_encoder import TransformerEncoder, TransformerEncoderWithConditioning
from .ms_encoder.query_transformer import QueryTransformer
from .anchor.dynamic_aggregator import DynamicAggregator
from .anchor.cross_attention_conditioning import CrossAttentionConditioning, ZeroCondition
from .heads.fragment_tree_head import (
    FingerprintPredictionHead, FragmentTreeHead, PrecursorAdductHead,
    PrecursorFormulaHead, RareElementCountHead,
)
from .heads.query_heads import ElementQueryFormulaHead, CDDDQueryPredictionHead
from .losses.multi_task_loss import MultiTaskLoss
from ..data.adduct_normalizer import SPECTRA_ADDUCT_MASS_CORRECTION


class MSEncoderWrapper(nn.Module):
    """
    Complete mass spectrometry encoder with all components.

    This wrapper combines:
    - Peak encoding (m/z, intensity, conditions)
    - Transformer encoder
    - Optional anchor conditioning
    - Prediction heads for fingerprints and fragment tree
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_transformer_layers: int = 4,
        num_heads: int = 8,
        num_soft_bins: int = 256,
        num_fourier_freqs: int = 16,
        num_ion_modes: int = 2,
        num_adducts: int = None,  # Deprecated: use num_spectra_adducts + num_ft_adducts
        num_spectra_adducts: int = None,
        num_ft_adducts: int = None,
        dropout: float = 0.1,
        # Anchor conditioning
        use_anchor_conditioning: bool = True,
        num_anchors: int = 512,
        num_aggregated: int = 4,
        # Prediction heads
        fp_dim: int = 7075,
        fp_output_type: str = 'count',
        num_atom_types: int = 6,
        atom_types: list = None,
        # Loss configuration
        ft_adduct_list: list = None,
        spectra_adduct_list: list = None,
        atom_masses: list = None,
        element_loss_weights_zero: list = None,
        element_loss_weights_nonzero: list = None,
        element_std_nz: list = None,
        # Loss weights
        lambda_fp: float = 1.0,
        lambda_atom: float = 1.0,
        lambda_adduct: float = 1.0,
        lambda_parent: float = 1.0,
        lambda_mass: float = 0.1,
        lambda_precursor_atom: float = 2.0,
        lambda_precursor_mass: float = 0.0,
        parent_loss_gamma: float = 2.0,
        # Query transformer options
        use_query_transformer: bool = False,
        num_query_transformer_layers: int = 1,
        num_element_queries: int = None,
        num_cddd_queries: int = 8,
        query_attention_heads: int = None,
        # Adduct conditioning for formula head (E19)
        use_adduct_conditioning: bool = False,
        adduct_emb_dim: int = 32,
        # Head regularization (peak dropout + stronger head dropout)
        head_dropout: float = None,
        # Rare element count classification (E21)
        rare_elements: list = None,
        rare_element_bins: dict = None,
        rare_element_class_weights: dict = None,
        rare_element_class_to_count: dict = None,
        lambda_rare_count: float = 1.0,
    ):
        """
        Args:
            hidden_dim: Hidden dimension for all components
            num_transformer_layers: Number of transformer layers
            num_heads: Number of attention heads
            num_soft_bins: Number of soft bin centers
            num_fourier_freqs: Number of Fourier frequencies
            num_ion_modes: Number of ion modes
            num_adducts: Deprecated. Use num_spectra_adducts + num_ft_adducts.
            num_spectra_adducts: Number of spectra table adduct types (including Unknown).
                Controls adduct_emb size and PrecursorAdductHead output dim.
            num_ft_adducts: Number of fragment tree child ion adduct types.
                Controls FragmentTreeHead adduct_head output dim.
            dropout: Dropout probability
            use_anchor_conditioning: Whether to use anchor conditioning
            num_anchors: Number K of anchor spectra
            num_aggregated: Number M of aggregated vectors per anchor
            fp_dim: Fingerprint output dimension
            num_atom_types: Number of atom types (6 for C,H,O,N,S,P)
            atom_types: Ordered list of element symbols (e.g. ['C','H','O','N','S','P']).
                Required when rare element classification is enabled.
            lambda_*: Loss weights
            element_loss_weights_zero: Per-element weight for target == 0 positions.
            element_loss_weights_nonzero: Per-element weight for target > 0 positions.
            use_query_transformer: If True, use query transformer to aggregate
                peak information into multiple read-out vectors for formula and
                CDDD prediction instead of a single CLS token.
            num_query_transformer_layers: Number of cross-attention layers in the
                query transformer.
            num_element_queries: Number of learnable element queries. Defaults to
                num_atom_types so there is one query per element.
            num_cddd_queries: Number of learnable CDDD queries. The CDDD target
                is split into this many chunks, each predicted by one query.
            query_attention_heads: Number of attention heads in query transformer
                layers. Defaults to num_heads.
            use_adduct_conditioning: If True, feed adduct embedding and mass
                correction into the precursor formula head.
            adduct_emb_dim: Dimension of the adduct embedding used for formula
                head conditioning.
            rare_elements: List of element symbols to predict with a discrete
                count classifier instead of regression (e.g. ['S','P','Cl','F','Br','I']).
            rare_element_bins: Dict mapping each rare element to its bin edges.
            rare_element_class_weights: Dict mapping each rare element to a list
                of CrossEntropy class weights.
            rare_element_class_to_count: Dict mapping each rare element to a list
                of representative counts for each class.
            lambda_rare_count: Weight for the rare element classification loss.
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_anchor_conditioning = use_anchor_conditioning
        self.use_adduct_conditioning = use_adduct_conditioning
        self.adduct_emb_dim = adduct_emb_dim
        self.num_anchors = num_anchors
        self.head_dropout = head_dropout if head_dropout is not None else dropout

        # Resolve adduct counts with backward compatibility
        if num_spectra_adducts is not None and num_ft_adducts is not None:
            _num_spectra = num_spectra_adducts
            _num_ft = num_ft_adducts
        elif num_adducts is not None:
            _num_spectra = num_adducts
            _num_ft = num_adducts
        else:
            raise ValueError(
                "Must provide either (num_spectra_adducts, num_ft_adducts) "
                "or num_adducts (deprecated)"
            )

        # 1. Peak encoder
        self.peaks_encoder = PeaksEncoder(
            hidden_dim=hidden_dim,
            num_soft_bins=num_soft_bins,
            num_fourier_freqs=num_fourier_freqs,
            num_ion_modes=num_ion_modes,
            num_adducts=_num_spectra,
            dropout=dropout,
        )

        # 2. Transformer encoder
        if use_anchor_conditioning:
            self.transformer = TransformerEncoderWithConditioning(
                hidden_dim=hidden_dim,
                num_layers=num_transformer_layers,
                num_heads=num_heads,
                dropout=dropout,
            )
        else:
            self.transformer = TransformerEncoder(
                hidden_dim=hidden_dim,
                num_layers=num_transformer_layers,
                num_heads=num_heads,
                dropout=dropout,
            )

        # 3. Anchor conditioning components
        if use_anchor_conditioning:
            self.anchor_aggregator = DynamicAggregator(
                hidden_dim=hidden_dim,
                num_heads=4,
                num_aggregated=num_aggregated,
            )
            # Learnable zero condition for unconditional mode
            self.zero_condition = ZeroCondition(hidden_dim)

        # 4. Prediction heads
        self.fingerprint_head = FingerprintPredictionHead(
            hidden_dim=hidden_dim,
            fp_dim=fp_dim,
            dropout=dropout,
        )
        # Build adduct mass correction list aligned with spectra_adduct_list
        _spectra_adduct_list = spectra_adduct_list
        if _spectra_adduct_list is None:
            _spectra_adduct_list = [f'ADDUCT_{i}' for i in range(_num_spectra)]
        adduct_mass_corrections = [SPECTRA_ADDUCT_MASS_CORRECTION.get(a, 0.0) for a in _spectra_adduct_list]

        # Precursor formula head: predicts precursor molecular formula from CLS token
        self.precursor_formula_head = PrecursorFormulaHead(
            hidden_dim=hidden_dim,
            num_atom_types=num_atom_types,
            hidden_dim_mlp=256,
            dropout=self.head_dropout,
            num_adducts=_num_spectra if use_adduct_conditioning else None,
            adduct_emb_dim=adduct_emb_dim,
            use_adduct_mass=True,
            adduct_mass_corrections=adduct_mass_corrections,
        )
        # Precursor adduct head: predicts parent ion adduct from CLS token
        self.precursor_adduct_head = PrecursorAdductHead(
            hidden_dim=hidden_dim,
            num_adducts=_num_spectra,
            hidden_dim_mlp=256,
            dropout=dropout,
        )
        # Fragment tree head: predicts atom counts, child ion adducts, and parent relations
        self.fragment_tree_head = FragmentTreeHead(
            hidden_dim=hidden_dim,
            num_atom_types=num_atom_types,
            num_adducts=_num_ft,
            dropout=dropout,
        )

        # 5. Query transformer and query-based heads (optional)
        # Rare element classification setup
        self.rare_elements = list(rare_elements) if rare_elements else []
        self.rare_element_bins = rare_element_bins or {}
        self.rare_element_class_to_count = rare_element_class_to_count or {}
        self.use_rare_element_classification = (
            len(self.rare_elements) > 0
            and self.rare_element_bins
            and self.rare_element_class_to_count
        )
        self.rare_element_to_idx = {}
        if self.use_rare_element_classification:
            for e in self.rare_elements:
                if e not in self.rare_element_bins:
                    raise ValueError(f"rare_element_bins missing for element {e}")
                if e not in self.rare_element_class_to_count:
                    raise ValueError(f"rare_element_class_to_count missing for element {e}")
                if e not in atom_types:
                    raise ValueError(f"rare element {e} not in atom_types {atom_types}")
                self.rare_element_to_idx[e] = atom_types.index(e)
            self.rare_element_count_head = RareElementCountHead(
                input_dim=hidden_dim,
                rare_elements=self.rare_elements,
                rare_element_bins=self.rare_element_bins,
                hidden_dim_mlp=hidden_dim,
                dropout=dropout,
            )
        else:
            self.rare_element_count_head = None

        self.use_query_transformer = use_query_transformer
        if use_query_transformer:
            _num_element_queries = num_element_queries if num_element_queries is not None else num_atom_types
            _num_cddd_queries = num_cddd_queries
            _query_heads = query_attention_heads if query_attention_heads is not None else num_heads

            # Current ElementQueryFormulaHead assumes one query per output element.
            if _num_element_queries != num_atom_types:
                raise ValueError(
                    f"num_element_queries ({_num_element_queries}) must equal "
                    f"num_atom_types ({num_atom_types}) for the current "
                    f"ElementQueryFormulaHead implementation."
                )

            self.num_element_queries = _num_element_queries
            self.num_cddd_queries = _num_cddd_queries

            # Learnable query embeddings. Small normal init; they will be updated
            # via cross-attention with the peak embeddings.
            self.element_queries = nn.Parameter(
                torch.randn(1, _num_element_queries, hidden_dim) * 0.02
            )
            self.cddd_queries = nn.Parameter(
                torch.randn(1, _num_cddd_queries, hidden_dim) * 0.02
            )

            self.query_transformer = QueryTransformer(
                hidden_dim=hidden_dim,
                num_heads=_query_heads,
                num_layers=num_query_transformer_layers,
                dropout=dropout,
            )

            # Replace CLS-based heads with query-based heads. Keep the same
            # attribute names so that the rest of the training/eval code does
            # not need to branch.
            self.precursor_formula_head = ElementQueryFormulaHead(
                hidden_dim=hidden_dim,
                num_atom_types=num_atom_types,
                hidden_dim_mlp=hidden_dim,
                dropout=dropout,
                num_adducts=_num_spectra if use_adduct_conditioning else None,
                adduct_emb_dim=adduct_emb_dim,
                use_adduct_mass=True,
                adduct_mass_corrections=adduct_mass_corrections,
            )
            self.fingerprint_head = CDDDQueryPredictionHead(
                hidden_dim=hidden_dim,
                cddd_dim=fp_dim,
                num_queries=_num_cddd_queries,
                hidden_dim_mlp=hidden_dim * 2,
                dropout=dropout,
            )

        # 6. Loss function
        self.loss_fn = MultiTaskLoss(
            lambda_fp=lambda_fp,
            lambda_atom=lambda_atom,
            lambda_adduct=lambda_adduct,
            lambda_parent=lambda_parent,
            lambda_mass=lambda_mass,
            lambda_precursor_atom=lambda_precursor_atom,
            lambda_precursor_mass=lambda_precursor_mass,
            parent_loss_gamma=parent_loss_gamma,
            fp_output_type=fp_output_type,
            fp_nonzero_weight=5.0,
            ft_adduct_list=ft_adduct_list,
            spectra_adduct_list=_spectra_adduct_list,
            atom_masses=atom_masses,
            element_loss_weights_zero=element_loss_weights_zero,
            element_loss_weights_nonzero=element_loss_weights_nonzero,
            element_std_nz=element_std_nz,
            atom_types=atom_types,
            rare_elements=self.rare_elements,
            rare_element_bins=self.rare_element_bins,
            rare_element_class_weights=rare_element_class_weights,
            rare_element_class_to_count=self.rare_element_class_to_count,
            lambda_rare_count=lambda_rare_count,
        )

    def encode_spectrum(
        self,
        mz: torch.Tensor,
        intensity: torch.Tensor,
        collision_energy: torch.Tensor = None,
        is_nce: torch.Tensor = None,
        ion_mode: torch.Tensor = None,
        adduct: torch.Tensor = None,
        precursor_mask: torch.Tensor = None,
        anchor_encodings: torch.Tensor = None,
        mask: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Encode a spectrum through the full pipeline.

        Args:
            mz: m/z values, shape (B, N)
            intensity: Peak intensities, shape (B, N)
            collision_energy: Collision energy, shape (B,) or (B, 1)
            is_nce: NCE flag (0=Normal CE, 1=NCE mode), shape (B,)
            ion_mode: Ion mode, shape (B,)
            adduct: Adduct type, shape (B,)
            precursor_mask: Precursor mask, shape (B, N)
            anchor_encodings: Pre-computed anchor encodings, shape (K, N, C)
            mask: Attention mask, shape (B, N)

        Returns:
            Tuple of:
            - cls_output: [CLS] token output, shape (B, C). Used by the standard
                fingerprint and precursor-formula heads when
                `use_query_transformer=False`. When query transformer is enabled,
                these predictions come from `aggregate_queries()` instead.
            - all_outputs: Full transformer outputs, shape (B, N+1, C)
            - extended_mask: Attention mask including CLS token, shape (B, N+1).
                True means valid position. None if input mask was None.
        """
        # Encode peaks
        peak_emb = self.peaks_encoder(
            mz=mz,
            intensity=intensity,
            collision_energy=collision_energy,
            is_nce=is_nce,
            ion_mode=ion_mode,
            adduct=adduct,
            precursor_mask=precursor_mask,
        )  # (B, N+1, C)

        # Get condition from anchors
        condition = None
        if self.use_anchor_conditioning:
            if anchor_encodings is not None:
                # Aggregate anchor encodings (K, N, C) -> (K, M, C)
                condition = self.anchor_aggregator(anchor_encodings)
                # Flatten to batch: (K, M, C) -> (B, K*M, C)
                # This avoids the fragile shape inference in CrossAttentionConditioning
                # that fails when batch size B accidentally equals anchor count K.
                B = peak_emb.size(0)
                condition = condition.unsqueeze(0).expand(B, -1, -1, -1).reshape(B, -1, self.hidden_dim)
            else:
                # Unconditional: use learnable zero condition (B, 1, C)
                B = peak_emb.size(0)
                condition = self.zero_condition(B)

        # Adjust mask for CLS token: prepend True (CLS is always valid)
        if mask is not None:
            # mask: (B, N) -> prepend True for CLS: (B, N+1)
            cls_mask = torch.ones(mask.size(0), 1, dtype=mask.dtype, device=mask.device)
            extended_mask = torch.cat([cls_mask, mask], dim=1)
        else:
            extended_mask = None

        # Transformer encoding
        if isinstance(self.transformer, TransformerEncoderWithConditioning):
            transformer_out = self.transformer(
                peak_emb,
                condition=condition,
                mask=extended_mask,
            )  # (B, N+1, C)
        else:
            transformer_out = self.transformer(peak_emb, mask=extended_mask)  # (B, N+1, C)

        # Extract CLS output (first token)
        cls_output = transformer_out[:, 0, :]  # (B, C)

        return cls_output, transformer_out, extended_mask

    def aggregate_queries(
        self,
        transformer_out: torch.Tensor,
        extended_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Aggregate peak embeddings into element and CDDD query outputs.

        Args:
            transformer_out: Full transformer output incl. CLS, shape (B, N+1, C).
            extended_mask: Attention mask for transformer_out, shape (B, N+1).
                True means valid position.

        Returns:
            Tuple of:
            - element_query_out: (B, num_element_queries, C)
            - cddd_query_out: (B, num_cddd_queries, C)
        """
        B = transformer_out.size(0)
        element_queries = self.element_queries.expand(B, -1, -1)
        cddd_queries = self.cddd_queries.expand(B, -1, -1)

        element_query_out = self.query_transformer(
            element_queries, transformer_out, mask=extended_mask
        )
        cddd_query_out = self.query_transformer(
            cddd_queries, transformer_out, mask=extended_mask
        )
        return element_query_out, cddd_query_out

    def encode_anchors(
        self,
        mz: torch.Tensor,
        intensity: torch.Tensor,
        collision_energy: torch.Tensor = None,
        is_nce: torch.Tensor = None,
        ion_mode: torch.Tensor = None,
        adduct: torch.Tensor = None,
        precursor_mask: torch.Tensor = None,
        anchor_batch_size: int = 32,
    ) -> torch.Tensor:
        """
        Encode anchor spectra into anchor_encodings for conditioning.

        Uses the peak encoder (without the transformer) to produce
        peak-level embeddings, then strips the CLS token.

        IMPORTANT: Processes anchors in mini-batches to avoid OOM from
        DeltaEmbedding's NxN pairwise difference matrix. For N=500 peaks,
        a single batch of 512 anchors would create a (512, 500, 500) tensor
        (~512MB) and its Fourier encoding (~16GB), which exceeds GPU memory.

        Args:
            mz: m/z values, shape (K, N)
            intensity: Peak intensities, shape (K, N)
            collision_energy: Collision energy, shape (K,) or (K, 1)
            is_nce: NCE flag (0=Normal CE, 1=NCE mode), shape (K,)
            ion_mode: Ion mode, shape (K,)
            adduct: Adduct type, shape (K,)
            precursor_mask: Precursor mask, shape (K, N)
            anchor_batch_size: Number of anchors to encode per sub-batch

        Returns:
            anchor_encodings: shape (K, N, C) — peak-level encodings without CLS
        """
        K = mz.size(0)
        if K <= anchor_batch_size:
            peak_emb = self.peaks_encoder(
                mz=mz,
                intensity=intensity,
                collision_energy=collision_energy,
                is_nce=is_nce,
                ion_mode=ion_mode,
                adduct=adduct,
                precursor_mask=precursor_mask,
            )  # (K, N+1, C)
            return peak_emb[:, 1:, :]  # (K, N, C)

        # Process in sub-batches to avoid OOM from DeltaEmbedding's NxN matrix
        results = []
        for i in range(0, K, anchor_batch_size):
            end = min(i + anchor_batch_size, K)
            batch_raw = {
                'mz': mz[i:end],
                'intensity': intensity[i:end],
                'collision_energy': collision_energy[i:end] if collision_energy is not None else None,
                'is_nce': is_nce[i:end] if is_nce is not None else None,
                'ion_mode': ion_mode[i:end] if ion_mode is not None else None,
                'adduct': adduct[i:end] if adduct is not None else None,
                'precursor_mask': precursor_mask[i:end] if precursor_mask is not None else None,
            }
            peak_emb = self.peaks_encoder(**batch_raw)  # (sub_K, N+1, C)
            results.append(peak_emb[:, 1:, :])  # (sub_K, N, C)

        return torch.cat(results, dim=0)  # (K, N, C)

    def forward(
        self,
        mz: torch.Tensor,
        intensity: torch.Tensor,
        collision_energy: torch.Tensor = None,
        is_nce: torch.Tensor = None,
        ion_mode: torch.Tensor = None,
        adduct: torch.Tensor = None,
        precursor_mask: torch.Tensor = None,
        anchor_encodings: torch.Tensor = None,
        mask: torch.Tensor = None,
        return_loss: bool = False,
        precursor_mz: torch.Tensor = None,
        **targets,
    ) -> dict:
        """
        Full forward pass with optional loss computation.

        Args:
            mz: m/z values, shape (B, N)
            intensity: Peak intensities, shape (B, N)
            collision_energy: Collision energy
            is_nce: NCE flag (0=Normal CE, 1=NCE mode)
            ion_mode: Ion mode
            adduct: Adduct type
            precursor_mask: Precursor mask
            anchor_encodings: Anchor encodings
            mask: Attention mask
            return_loss: Whether to compute loss
            precursor_mz: Observed precursor m/z, shape (B,). Required for the
                precursor-level mass consistency loss (E18).
            **targets: Target tensors for loss computation (fingerprint, atom_counts, etc.)

        Returns:
            Dict with predictions and optionally losses
        """
        # Encode spectrum
        cls_output, transformer_out, extended_mask = self.encode_spectrum(
            mz=mz,
            intensity=intensity,
            collision_energy=collision_energy,
            is_nce=is_nce,
            ion_mode=ion_mode,
            adduct=adduct,
            precursor_mask=precursor_mask,
            anchor_encodings=anchor_encodings,
            mask=mask,
        )

        # Remove CLS token from transformer output for peak-level predictions
        peak_outputs = transformer_out[:, 1:, :]  # (B, N, C)

        # Extract precursor peak encoding for adduct prediction
        # precursor_mask: (B, N), peak_outputs: (B, N, C)
        if precursor_mask is not None:
            precursor_mask_expanded = precursor_mask.unsqueeze(-1)  # (B, N, 1)
            precursor_encoding = (peak_outputs * precursor_mask_expanded).sum(dim=1)  # (B, C)
        else:
            # Fallback to CLS if no mask provided
            precursor_encoding = cls_output

        # Aggregate with query transformer if enabled
        if self.use_query_transformer:
            element_query_out, cddd_query_out = self.aggregate_queries(
                transformer_out, extended_mask=extended_mask
            )
            fingerprint_out = self.fingerprint_head(cddd_query_out)
            precursor_formula_out = self.precursor_formula_head(
                element_query_out, adduct_index=adduct
            )
        else:
            fingerprint_out = self.fingerprint_head(cls_output)
            precursor_formula_out = self.precursor_formula_head(
                cls_output, adduct_index=adduct
            )

        # Rare element count classification (E21)
        rare_logits = None
        if self.use_rare_element_classification:
            rare_logits = self.rare_element_count_head(cls_output)
            rare_counts = self.rare_element_count_head.predict_counts(rare_logits)
            for elem, idx in self.rare_element_to_idx.items():
                precursor_formula_out[:, idx] = rare_counts[elem].to(
                    precursor_formula_out.dtype
                )

        # Predictions
        ft_outputs = self.fragment_tree_head(peak_outputs)
        predictions = {
            'fingerprint': fingerprint_out,  # (B, fp_dim)
            'precursor_atom_counts': precursor_formula_out,  # (B, num_atom_types)
            'precursor_adduct_logits': self.precursor_adduct_head(precursor_encoding),  # (B, num_spectra_adducts)
            'atom_counts': ft_outputs['atom_counts'],
            'adduct_logits': ft_outputs['adduct_logits'],  # Child ion adducts
            'parent_probs': ft_outputs['parent_probs'],
        }
        if rare_logits is not None:
            predictions['precursor_rare_element_logits'] = rare_logits

        if return_loss:
            # Extract masks from targets if present
            adduct_known_mask = targets.pop('adduct_known_mask', None)
            fragment_tree_valid_mask = targets.pop('fragment_tree_valid_mask', None)
            explained_peak_mask = targets.pop('explained_peak_mask', None)
            theoretical_mz = targets.pop('theoretical_mz', None)
            losses = self.loss_fn(
                predictions, targets, theoretical_mz=theoretical_mz,
                adduct_known_mask=adduct_known_mask,
                fragment_tree_valid_mask=fragment_tree_valid_mask,
                explained_peak_mask=explained_peak_mask,
                adduct_index=adduct,
                precursor_mask=precursor_mask,
                precursor_mz=precursor_mz,
            )
            predictions['losses'] = losses

        return predictions

    def predict_fingerprint(self, mz: torch.Tensor, intensity: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Convenience method for fingerprint/CDDD prediction only.

        Returns:
            Fingerprint/CDDD logits, shape (B, fp_dim)
        """
        cls_output, transformer_out, extended_mask = self.encode_spectrum(mz, intensity, **kwargs)
        if self.use_query_transformer:
            _, cddd_query_out = self.aggregate_queries(transformer_out, extended_mask=extended_mask)
            return self.fingerprint_head(cddd_query_out)
        return self.fingerprint_head(cls_output)


class MSEncoderSimple(nn.Module):
    """
    Simplified MS encoder for quick testing without all features.

    Excludes:
    - Anchor conditioning
    - Multiple condition embeddings
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_transformer_layers: int = 4,
        num_heads: int = 8,
        num_soft_bins: int = 256,
        fp_dim: int = 7075,
        fp_output_type: str = 'count',
        dropout: float = 0.1,
    ):
        super().__init__()

        self.peaks_encoder = PeaksEncoderSimple(
            hidden_dim=hidden_dim,
            num_soft_bins=num_soft_bins,
        )
        self.transformer = TransformerEncoder(
            hidden_dim=hidden_dim,
            num_layers=num_transformer_layers,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.fingerprint_head = FingerprintPredictionHead(
            hidden_dim=hidden_dim,
            fp_dim=fp_dim,
        )

    def forward(self, mz: torch.Tensor, intensity: torch.Tensor, **kwargs) -> dict:
        """
        Forward pass.

        Args:
            mz: m/z values, shape (B, N)
            intensity: Peak intensities, shape (B, N)
            **kwargs: Optional condition features (collision_energy, is_nce)

        Returns:
            Dict with 'fingerprint' prediction
        """
        peak_emb = self.peaks_encoder(
            mz, intensity,
            collision_energy=kwargs.get('collision_energy'),
            is_nce=kwargs.get('is_nce'),
        )  # (B, N+1, C)
        transformer_out = self.transformer(peak_emb)  # (B, N+1, C)
        cls_output = transformer_out[:, 0, :]  # (B, C)
        return {'fingerprint': self.fingerprint_head(cls_output)}