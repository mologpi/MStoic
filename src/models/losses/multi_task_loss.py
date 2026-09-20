"""
Loss functions for multi-task learning.
"""

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..heads.fragment_tree_head import counts_to_class_indices


class FocalLoss(nn.Module):
    """
    Focal loss for handling class imbalance in fingerprint prediction.
    """

    def __init__(self, gamma: float = 2.0, reduction: str = 'mean'):
        """
        Args:
            gamma: Focusing parameter
            reduction: 'mean' or 'none'
        """
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predictions (logits), shape (B, fp_dim)
            target: Targets (0/1), shape (B, fp_dim)

        Returns:
            Focal loss
        """
        # Compute probability of the true class for focal weighting
        p = torch.sigmoid(pred)
        p = p.clamp(min=1e-7, max=1 - 1e-7)  # avoid exact 0/1 for log stability
        # p_t = p for positive class, 1-p for negative class
        p_t = p * target + (1 - p) * (1 - target)
        # Cross-entropy from probabilities (p already computed above)
        ce = F.binary_cross_entropy(p, target, reduction='none')
        focal_weight = (1 - p_t) ** self.gamma
        loss = focal_weight * ce

        if self.reduction == 'mean':
            return loss.mean()
        return loss


class WeightedBCELoss(nn.Module):
    """
    Weighted Binary Cross Entropy for handling class imbalance.

    Weights are computed based on positive sample ratio in the target.
    """

    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predictions (logits), shape (B, D)
            target: Targets (0/1), shape (B, D)

        Returns:
            Weighted BCE loss
        """
        # Compute positive ratio for each dimension
        pos_ratio = target.mean(dim=0)  # (D,)
        # Clamp to avoid extreme weights for very rare (pos_ratio -> 0)
        # or ubiquitous (pos_ratio -> 1) classes, which can cause
        # gradient explosion or collapse after normalization.
        pos_ratio = pos_ratio.clamp(min=1e-4, max=0.9999)
        # Weight inversely proportional to class frequency
        weights = 1.0 / pos_ratio
        weights = weights / weights.mean()

        # Apply weights
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        weighted_bce = bce * weights.unsqueeze(0)

        if self.reduction == 'mean':
            return weighted_bce.mean()
        return weighted_bce


class IntegerAwareSmoothL1Loss(nn.Module):
    """
    Smooth L1 loss with an additional penalty for crossing integer boundaries.

    In count regression, a prediction of 5.49 (target=5) rounds correctly to 5,
    but 5.51 rounds incorrectly to 6. Standard SmoothL1 treats these almost
    identically (loss 0.49 vs 0.51). This loss adds a fixed penalty when the
    prediction falls outside the correct rounding interval [target-0.5, target+0.5).

    This makes the loss landscape much sharper around integer decision boundaries,
    pushing the network to make definitive 0/1/2... predictions rather than
    hovering in ambiguous regions (e.g. 0.4 for a target of 0).
    """

    def __init__(self, beta: float = 1.0, boundary_penalty: float = 0.5):
        super().__init__()
        self.beta = beta
        self.boundary_penalty = boundary_penalty

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predicted counts, any shape.
            target: Target counts, same shape as pred.

        Returns:
            Loss tensor, same shape as inputs.
        """
        # Base SmoothL1 (Huber) loss
        base = F.smooth_l1_loss(pred, target, reduction='none', beta=self.beta)

        # Integer boundary penalty:
        # Correct rounding interval for 'target' is [target-0.5, target+0.5).
        lower = target - 0.5
        upper = target + 0.5
        in_range = (pred >= lower) & (pred < upper)
        penalty = (~in_range).float() * self.boundary_penalty

        return base + penalty


class MultiTaskLoss(nn.Module):
    """
    Combined loss for multi-task learning.

    Tasks:
    - Fingerprint prediction (BCE)
    - Precursor adduct prediction (CrossEntropy with mask)
    - Atom count prediction (SmoothL1 with mask)
    - Child ion adduct prediction (BCE with mask)
    - Parent relation prediction (BCE with mask)
    - Mass constraint (SmoothL1)

    Loss masking:
    - adduct_known_mask: 1 where precursor adduct is known (not Unknown), 0 otherwise
    - fragment_tree_valid_mask: 1 where fragment tree data is valid, 0 for unexplained
    """

    def __init__(
        self,
        lambda_fp: float = 1.0,
        lambda_atom: float = 1.0,
        lambda_adduct: float = 1.0,
        lambda_parent: float = 1.0,
        lambda_mass: float = 0.1,
        lambda_precursor_atom: float = 2.0,
        lambda_precursor_mass: float = 0.0,
        parent_loss_gamma: float = 2.0,
        fp_output_type: str = 'count',
        fp_nonzero_weight: float = 5.0,
        ft_adduct_list: list = None,
        spectra_adduct_list: list = None,
        atom_masses: list = None,
        atom_types: list = None,
        element_loss_weights_zero: list = None,
        element_loss_weights_nonzero: list = None,
        element_std_nz: list = None,
        rare_elements: list = None,
        rare_element_bins: dict = None,
        rare_element_class_weights: dict = None,
        rare_element_class_to_count: dict = None,
        lambda_rare_count: float = 1.0,
    ):
        """
        Args:
            lambda_fp: Weight for fingerprint loss
            lambda_atom: Weight for atom count loss (peak-level, fragment tree)
            lambda_adduct: Weight for adduct loss
            lambda_parent: Weight for parent relation loss
            lambda_mass: Weight for mass constraint loss (peak-level atom_counts)
            lambda_precursor_atom: Weight for precursor formula prediction loss.
            lambda_precursor_mass: Weight for precursor-level mass consistency loss.
                Supervises the neutral mass implied by `precursor_atom_counts`
                against `precursor_mz - adduct_mass`, using straight-through
                rounding to avoid encouraging fractional atom counts.
                Higher than lambda_atom because this head uses global CLS token
                and has 100% supervision coverage (from DB formula fallback).
            parent_loss_gamma: Focal loss gamma for parent relation.
                0.0 = standard BCE (backward compatible).
                2.0 = default focal loss to handle extreme class imbalance.
            fp_output_type: Fingerprint target type:
                'binary' -> BCEWithLogitsLoss (0/1 bits)
                'count'  -> SmoothL1Loss (count-based fingerprints, e.g. Morgan counts)
                'continuous' -> MSELoss (pretrained molecular encodings)
            fp_nonzero_weight: Weight multiplier for non-zero fingerprint positions
                (only used when fp_output_type='count').
                Default 5.0 upweights sparse non-zero bits so they are not drowned
                out by the large number of zero positions.
            element_loss_weights_zero: Per-element weight for target == 0 positions.
                If None, defaults to 1.0 for all elements.
            element_loss_weights_nonzero: Per-element weight for target > 0 positions.
                If None, defaults to 1.0 for all elements.
            atom_types: List of element symbols in the same order as atom_masses.
                Required when rare element classification is enabled.
            element_std_nz: Per-element standard deviation (computed on non-zero
                samples from the training set). If provided, atom count predictions
                and targets are divided by these values before loss computation.
                DISABLED by default (v15 showed it collapses C/H predictions).
            rare_elements: List of element symbols handled by the rare-element
                count classification head (E21). These elements are excluded from
                the precursor atom regression loss and supervised with CrossEntropy.
            rare_element_bins: Dict mapping each rare element to its bin edges.
            rare_element_class_weights: Dict mapping each rare element to a list
                of per-class CrossEntropy weights.
            rare_element_class_to_count: Dict mapping each rare element to a list
                of representative counts for each class (used for evaluation).
            lambda_rare_count: Weight for the rare element classification loss.
        """
        super().__init__()

        self.lambda_fp = lambda_fp
        self.lambda_atom = lambda_atom
        self.lambda_adduct = lambda_adduct
        self.lambda_parent = lambda_parent
        self.lambda_mass = lambda_mass
        self.lambda_precursor_atom = lambda_precursor_atom
        self.lambda_precursor_mass = lambda_precursor_mass
        self.lambda_rare_count = lambda_rare_count
        self.parent_loss_gamma = parent_loss_gamma

        self.rare_elements = list(rare_elements) if rare_elements else []
        self.rare_element_bins = rare_element_bins or {}
        self.rare_element_class_to_count = rare_element_class_to_count or {}
        self.use_rare_element_classification = (
            len(self.rare_elements) > 0
            and self.rare_element_bins
            and rare_element_class_weights is not None
            and self.rare_element_class_to_count
        )
        self.rare_element_to_idx = {}
        if self.use_rare_element_classification:
            if atom_types is None:
                raise ValueError("atom_types is required when rare_elements is set")
            for e in self.rare_elements:
                if e not in atom_types:
                    raise ValueError(f"rare element {e} not in atom_types {atom_types}")
                self.rare_element_to_idx[e] = atom_types.index(e)
                if e not in self.rare_element_bins:
                    raise ValueError(f"rare_element_bins missing for element {e}")
                if e not in self.rare_element_class_to_count:
                    raise ValueError(f"rare_element_class_to_count missing for element {e}")
                weights = rare_element_class_weights[e]
                self.register_buffer(
                    f'rare_class_weight_{e}',
                    torch.tensor(weights, dtype=torch.float32),
                )
        self.fp_output_type = fp_output_type
        self.fp_nonzero_weight = fp_nonzero_weight

        if fp_output_type == 'binary':
            self.fp_loss_fn = nn.BCEWithLogitsLoss(reduction='none')
        elif fp_output_type == 'count':
            # Huber loss: robust to outliers, good for count regression
            self.fp_loss_fn = nn.SmoothL1Loss(reduction='none', beta=1.0)
        elif fp_output_type == 'continuous':
            self.fp_loss_fn = nn.MSELoss(reduction='none')
        else:
            raise ValueError(f"Unknown fp_output_type: {fp_output_type}")

        self.atom_loss_fn = IntegerAwareSmoothL1Loss(beta=1.0, boundary_penalty=0.5)
        self.precursor_adduct_loss_fn = nn.CrossEntropyLoss(reduction='mean', ignore_index=-100)
        self.child_adduct_loss_fn = nn.BCEWithLogitsLoss(reduction='none')
        if parent_loss_gamma > 0:
            self.parent_loss_fn = FocalLoss(gamma=parent_loss_gamma, reduction='none')
        else:
            self.parent_loss_fn = nn.BCEWithLogitsLoss(reduction='none')
        self.mass_loss_fn = nn.SmoothL1Loss(reduction='none')

        # Element masses for mass constraint
        if atom_masses is not None:
            self.register_buffer('element_masses', torch.tensor(atom_masses, dtype=torch.float32))
        else:
            # Fallback for backward compatibility
            self.register_buffer('element_masses', torch.tensor([
                12.0, 1.0078, 15.999, 14.007, 32.065, 30.974  # C, H, O, N, S, P
            ]))

        # Per-element weights for atom count loss (matrix form: zero vs nonzero)
        # Determine num_atoms for fallback initialization
        if atom_masses is not None:
            num_atoms = len(atom_masses)
        else:
            # Fallback for default element list: C, H, O, N, S, P
            num_atoms = 6

        # Matrix-style weights: separate weight for target==0 and target>0
        if element_loss_weights_zero is not None:
            self.register_buffer('element_loss_weights_zero',
                                 torch.tensor(element_loss_weights_zero, dtype=torch.float32))
        else:
            self.register_buffer('element_loss_weights_zero', torch.ones(num_atoms, dtype=torch.float32))

        if element_loss_weights_nonzero is not None:
            self.register_buffer('element_loss_weights_nonzero',
                                 torch.tensor(element_loss_weights_nonzero, dtype=torch.float32))
        else:
            self.register_buffer('element_loss_weights_nonzero', torch.ones(num_atoms, dtype=torch.float32))

        # Per-element standard deviation for normalization (std computed on non-zero samples)
        if element_std_nz is not None:
            self.register_buffer('element_std_nz',
                                 torch.tensor(element_std_nz, dtype=torch.float32))
        else:
            self.register_buffer('element_std_nz', None)

        # Ion mass corrections for fragment tree adduct types (child ions, in Da)
        # Dynamically built from ft_adduct_list to ensure order consistency with config
        if ft_adduct_list is not None:
            from ...data.adduct_normalizer import ION_MASS_CORRECTION
            corrections = [ION_MASS_CORRECTION.get(ion, 0.0) for ion in ft_adduct_list]
            self.register_buffer('ion_correction_vector', torch.tensor(corrections, dtype=torch.float32))
        else:
            # Fallback for backward compatibility
            # Order: [+2H, +3H, +4H, +5H, +H, -H, 0, 2H, 3H, 4H, 5H]
            H = 1.007825
            self.register_buffer('ion_correction_vector', torch.tensor([
                2*H, 3*H, 4*H, 5*H, H, -H, 0.0, -2*H, -3*H, -4*H, -5*H
            ]))

        # Ion mass corrections for spectra table adduct types (precursor ions, in Da)
        # Dynamically built from spectra_adduct_list to ensure order consistency with config.
        # The index into this vector is the spectra table adduct class index.
        if spectra_adduct_list is not None:
            from ...data.adduct_normalizer import SPECTRA_ADDUCT_MASS_CORRECTION
            spectra_corrections = [SPECTRA_ADDUCT_MASS_CORRECTION.get(adduct, 0.0) for adduct in spectra_adduct_list]
            self.register_buffer('spectra_adduct_correction_vector', torch.tensor(spectra_corrections, dtype=torch.float32))
        else:
            self.register_buffer('spectra_adduct_correction_vector', torch.tensor([0.0]))

    def forward(
        self,
        predictions: dict,
        targets: dict,
        theoretical_mz: torch.Tensor = None,
        adduct_known_mask: torch.Tensor = None,
        fragment_tree_valid_mask: torch.Tensor = None,
        explained_peak_mask: torch.Tensor = None,
        adduct_index: torch.Tensor = None,
        precursor_mask: torch.Tensor = None,
        precursor_mz: torch.Tensor = None,
    ) -> dict:
        """
        Compute weighted combination of all losses.

        Args:
            predictions: Dict with predicted values
            targets: Dict with target values
            theoretical_mz: Theoretical m/z from annotated formula+ion, shape (B, N).
                Only reliable annotations are included (bad ones filtered in dataloader).
            precursor_mz: Observed precursor m/z, shape (B,). Used by the precursor-level
                mass consistency loss (E18).
            adduct_known_mask: Mask for precursor adduct loss, shape (B,)
                1 = adduct is known (include in loss), 0 = Unknown (exclude)
            fragment_tree_valid_mask: Per-spectrum mask, shape (B,)
                1 = spectrum has valid fragment tree data, 0 = no fragment tree
            explained_peak_mask: Per-peak mask, shape (B, N)
                1 = peak has fragment tree annotation, 0 = unexplained
                Bad annotations are already filtered out in the dataloader.

        Returns:
            Dict with total_loss and individual losses
        """
        losses = {}

        # Fingerprint loss
        if 'fingerprint' in predictions and 'fingerprint' in targets:
            fp_pred = predictions['fingerprint']
            fp_target = targets['fingerprint']
            fp_loss = self.fp_loss_fn(fp_pred, fp_target)

            if self.fp_output_type == 'count' and self.fp_nonzero_weight != 1.0:
                # Upweight non-zero positions because fingerprints are very sparse
                # (e.g. ~200 non-zeros out of 7075 dims)
                weight = torch.ones_like(fp_target)
                weight[fp_target > 0] = self.fp_nonzero_weight
                fp_loss = (fp_loss * weight).sum() / weight.sum()
            else:
                fp_loss = fp_loss.mean()

            losses['fp'] = fp_loss * self.lambda_fp

        # Precursor adduct loss (parent ion adduct from spectra table)
        if 'precursor_adduct_logits' in predictions and 'precursor_adduct_targets' in targets:
            precursor_adduct_logits = predictions['precursor_adduct_logits']  # (B, C)
            precursor_adduct_targets = targets['precursor_adduct_targets']  # (B,) class indices

            if adduct_known_mask is not None:
                # Apply mask: only compute loss where adduct is known
                valid_mask = adduct_known_mask.bool()
                if valid_mask.sum() > 0:
                    valid_logits = precursor_adduct_logits[valid_mask]
                    valid_targets = precursor_adduct_targets[valid_mask]
                    precursor_adduct_loss = self.precursor_adduct_loss_fn(
                        valid_logits, valid_targets
                    )
                else:
                    precursor_adduct_loss = torch.tensor(0.0, device=precursor_adduct_logits.device)
            else:
                # No mask, compute full loss
                precursor_adduct_loss = self.precursor_adduct_loss_fn(
                    precursor_adduct_logits, precursor_adduct_targets
                )
            losses['adduct'] = precursor_adduct_loss * self.lambda_adduct

        # Atom count loss (only on peaks explained by fragment tree)
        if 'atom_counts' in predictions and 'atom_counts' in targets:
            atom_counts_pred = predictions['atom_counts']  # (B, N, num_atom_types)
            atom_counts_target = targets['atom_counts']  # (B, N, num_atom_types)

            # Per-element normalization: divide by std computed on non-zero samples.
            # This ensures gradient scales are comparable across elements:
            # C error of 5 (std=12.8) -> 0.39, Br error of 5 (std=0.61) -> 8.2.
            # Zero targets remain 0 after scaling, compatible with non-negative head output.
            if self.element_std_nz is not None:
                std = self.element_std_nz.to(atom_counts_pred.device)
                atom_counts_pred = atom_counts_pred / std.view(1, 1, -1)
                atom_counts_target = atom_counts_target / std.view(1, 1, -1)

            atom_loss = self.atom_loss_fn(atom_counts_pred, atom_counts_target)  # (B, N, num_atom_types)

            # Matrix-style per-element weighting:
            #   - target == 0 positions use element_loss_weights_zero
            #   - target > 0 positions use element_loss_weights_nonzero
            # This addresses both inter-element imbalance (C vs Cl importance)
            # and intra-element imbalance (0 vs >0 sparsity).
            w0 = self.element_loss_weights_zero.to(atom_loss.device)
            w1 = self.element_loss_weights_nonzero.to(atom_loss.device)
            assert w0.shape[0] == atom_loss.shape[-1], \
                f"element_loss_weights_zero shape {w0.shape} does not match atom_loss last dim {atom_loss.shape[-1]}"
            assert w1.shape[0] == atom_loss.shape[-1], \
                f"element_loss_weights_nonzero shape {w1.shape} does not match atom_loss last dim {atom_loss.shape[-1]}"

            nonzero_mask = (atom_counts_target > 0).float()
            weight_matrix = (
                w0.view(1, 1, -1) * (1.0 - nonzero_mask)
                + w1.view(1, 1, -1) * nonzero_mask
            )
            atom_loss = atom_loss * weight_matrix

            if explained_peak_mask is not None:
                # Per-peak masking: only compute loss for explained peaks
                mask = explained_peak_mask.unsqueeze(-1).expand_as(atom_loss)
                atom_loss = (atom_loss * mask).sum() / (mask.sum() + 1e-8)
            elif fragment_tree_valid_mask is not None:
                # Fallback: per-spectrum masking
                B = atom_loss.shape[0]
                mask = fragment_tree_valid_mask.float().view(B, 1, 1).expand_as(atom_loss)
                atom_loss = (atom_loss * mask).sum() / (mask.sum() + 1e-8)
            else:
                atom_loss = atom_loss.mean()
            losses['atom'] = atom_loss * self.lambda_atom

        # Precursor formula loss (global prediction from CLS token)
        # This head has 100% supervision coverage because all spectra have
        # a DB formula (used as fallback when fragment tree is missing).
        if 'precursor_atom_counts' in predictions and 'atom_counts' in targets and precursor_mask is not None:
            pred_p = predictions['precursor_atom_counts']  # (B, num_atom_types)
            tgt_peaks = targets['atom_counts']  # (B, N, num_atom_types)

            # Extract precursor target from per-peak atom_counts using precursor_mask
            p_idx = precursor_mask.long().argmax(dim=1)  # (B,)
            has_precursor = precursor_mask.any(dim=1)    # (B,)

            if has_precursor.any():
                tgt_p = tgt_peaks[has_precursor, p_idx[has_precursor]]  # (n, num_atom_types)
                pred_p_valid = pred_p[has_precursor]                     # (n, num_atom_types)

                precursor_atom_loss = self.atom_loss_fn(pred_p_valid, tgt_p)  # (n, num_atom_types)
                # Apply same per-element weighting as peak-level atom loss
                w0 = self.element_loss_weights_zero.to(precursor_atom_loss.device)
                w1 = self.element_loss_weights_nonzero.to(precursor_atom_loss.device)
                nonzero_mask = (tgt_p > 0).float()
                weight_matrix = (
                    w0.view(1, -1) * (1.0 - nonzero_mask)
                    + w1.view(1, -1) * nonzero_mask
                )
                # Exclude rare elements from regression loss (E21)
                if self.use_rare_element_classification:
                    for idx in self.rare_element_to_idx.values():
                        weight_matrix[:, idx] = 0.0
                precursor_atom_loss = (precursor_atom_loss * weight_matrix).sum() / (weight_matrix.sum() + 1e-8)
                losses['precursor_atom'] = precursor_atom_loss * self.lambda_precursor_atom

                # Rare element count classification loss (E21)
                if (self.use_rare_element_classification
                        and 'precursor_rare_element_logits' in predictions):
                    rare_loss = 0.0
                    for e in self.rare_elements:
                        idx = self.rare_element_to_idx[e]
                        logits = predictions['precursor_rare_element_logits'][e]  # (n, num_classes)
                        target_counts = tgt_p[:, idx]
                        target_classes = counts_to_class_indices(
                            target_counts, self.rare_element_bins[e]
                        )
                        class_weights = getattr(self, f'rare_class_weight_{e}').to(logits.device)
                        rare_loss = rare_loss + F.cross_entropy(
                            logits, target_classes, weight=class_weights, reduction='mean'
                        )
                    rare_loss = rare_loss / len(self.rare_elements)
                    losses['precursor_rare'] = rare_loss * self.lambda_rare_count

        # Precursor-level mass consistency loss (E18)
        # Supervise the neutral mass implied by the global precursor formula head:
        #   neutral_mass = round(precursor_atom_counts) @ atom_masses
        #   target = precursor_mz - adduct_mass_correction(adduct)
        # Uses straight-through rounding so the forward path sees integer counts
        # (preventing the network from exploiting fractional counts to fit mass),
        # while gradients still flow back to the raw predictions.
        if (self.lambda_precursor_mass > 0
            and precursor_mz is not None
            and 'precursor_atom_counts' in predictions
            and adduct_index is not None
            and self.spectra_adduct_correction_vector.numel() > 1):
            pred_p = predictions['precursor_atom_counts']  # (B, num_atom_types)
            # Straight-through estimator: forward = round, backward = identity
            pred_p_rounded = torch.round(pred_p) + (pred_p - pred_p.detach())
            pred_neutral_mass = pred_p_rounded @ self.element_masses.to(pred_p.device)  # (B,)

            adduct_corr = self.spectra_adduct_correction_vector.to(adduct_index.device)[adduct_index]  # (B,)
            target_neutral_mass = precursor_mz.to(pred_p.device).squeeze() - adduct_corr  # (B,)

            mass_mask = torch.ones_like(target_neutral_mass, dtype=torch.bool, device=pred_p.device)
            if adduct_known_mask is not None:
                mass_mask = mass_mask & adduct_known_mask.bool().to(pred_p.device)
            mass_mask = mass_mask & (precursor_mz.to(pred_p.device).squeeze() > 0)

            if mass_mask.any():
                pm_loss = self.mass_loss_fn(
                    pred_neutral_mass[mass_mask],
                    target_neutral_mass[mass_mask],
                )
                losses['precursor_mass'] = pm_loss.mean() * self.lambda_precursor_mass

        # Check if any spectrum has full fragment tree annotation
        has_full_ft = fragment_tree_valid_mask is None or (
            fragment_tree_valid_mask is not None and fragment_tree_valid_mask.any()
        )

        # Child ion adduct loss (only on peaks explained by fragment tree)
        if has_full_ft and 'adduct_logits' in predictions and 'adduct_targets' in targets:
            adduct_logits = predictions['adduct_logits']  # (B, N, C)
            adduct_targets = targets['adduct_targets']  # (B, N, C) one-hot
            adduct_loss = self.child_adduct_loss_fn(adduct_logits, adduct_targets)  # (B, N, C)

            if explained_peak_mask is not None:
                # Per-peak masking
                mask = explained_peak_mask.unsqueeze(-1).expand_as(adduct_loss)
                adduct_loss = (adduct_loss * mask).sum() / (mask.sum() + 1e-8)
            elif fragment_tree_valid_mask is not None:
                # Fallback: per-spectrum masking
                B, N, C = adduct_loss.shape
                mask = fragment_tree_valid_mask.float().view(B, 1, 1).expand(B, N, C)
                adduct_loss = (adduct_loss * mask).sum() / (mask.sum() + 1e-8)
            else:
                adduct_loss = adduct_loss.mean()
            losses['child_adduct'] = adduct_loss * self.lambda_adduct

        # Parent relation loss (only among explained peaks)
        if has_full_ft and 'parent_probs' in predictions and 'parent_targets' in targets:
            parent_loss = self.parent_loss_fn(
                predictions['parent_probs'],
                targets['parent_targets']
            )  # (B, N, N)

            if explained_peak_mask is not None:
                # Per-peak pair masking: both parent and child must be explained
                mask_2d = explained_peak_mask.unsqueeze(2) * explained_peak_mask.unsqueeze(1)
                parent_loss = (parent_loss * mask_2d).sum() / (mask_2d.sum() + 1e-8)
            elif fragment_tree_valid_mask is not None:
                # Fallback: per-spectrum masking
                B, N, _ = parent_loss.shape
                valid_per_spectrum = fragment_tree_valid_mask.float().view(B, 1, 1).expand(B, N, N)
                parent_loss = (parent_loss * valid_per_spectrum).sum() / (valid_per_spectrum.sum() + 1e-8)
            else:
                parent_loss = parent_loss.mean()
            losses['parent'] = parent_loss * self.lambda_parent

        # Mass constraint loss (only on explained peaks)
        # theoretical_mz already filtered for bad annotations in dataloader
        if theoretical_mz is not None and 'atom_counts' in predictions:
            predicted_counts = predictions['atom_counts']
            B, N, _ = predicted_counts.shape
            # Compute predicted neutral mass from atom counts
            predicted_mass = predicted_counts @ self.element_masses.to(predicted_counts.device)  # (B, N)

            # Build per-peak ion correction:
            #   - Precursor peak: use correction from spectrum adduct (spectra table)
            #   - Fragment peaks: use correction from fragment tree child ion type
            ion_corr = torch.zeros_like(predicted_mass)  # (B, N)

            # Fragment ion corrections from adduct_targets (FT child ions)
            if 'adduct_targets' in targets and targets['adduct_targets'] is not None:
                adduct_targets = targets['adduct_targets']  # (B, N, num_ft_ions)
                fragment_ion_corr = adduct_targets.float() @ self.ion_correction_vector.to(adduct_targets.device)
                ion_corr = ion_corr + fragment_ion_corr.squeeze(-1)  # (B, N)

            # Precursor ion correction from adduct_index (spectra table)
            # This overrides/adds to the precursor peak only, because FT root ion="" -> "0"
            # gives 0 correction, which is wrong for non-proton adducts like [M+Na]+.
            if adduct_index is not None and precursor_mask is not None:
                # adduct_index: (B,) class index into spectra_adduct_correction_vector
                # precursor_mask: (B, N) float, 1 at precursor position
                precursor_ion_corr = self.spectra_adduct_correction_vector.to(adduct_index.device)[adduct_index]  # (B,)
                ion_corr = ion_corr + precursor_ion_corr.unsqueeze(-1) * precursor_mask  # (B, N)

            predicted_mz = predicted_mass + ion_corr

            # Compare predicted m/z with theoretical target
            mass_loss = self.mass_loss_fn(predicted_mz, theoretical_mz)

            if explained_peak_mask is not None:
                mask = explained_peak_mask
                # Exclude precursor peaks when the spectrum's adduct is unknown.
                # Child ion mass constraints are still valid (their ion corrections
                # come from the fragment tree, not the precursor adduct).
                if adduct_known_mask is not None and precursor_mask is not None:
                    unknown_precursor = precursor_mask * (~adduct_known_mask.unsqueeze(-1)).float()
                    mask = mask * (1 - unknown_precursor)
                mass_loss = (mass_loss * mask).sum() / (mask.sum() + 1e-8)
            elif fragment_tree_valid_mask is not None:
                mass_loss = (mass_loss * fragment_tree_valid_mask.unsqueeze(-1)).sum() / (fragment_tree_valid_mask.sum() + 1e-8)

            losses['mass'] = mass_loss * self.lambda_mass

        # Total loss
        total_loss = sum(losses.values())
        losses['total'] = total_loss

        return losses


class MassConsistencyLoss(nn.Module):
    """
    Additional mass consistency loss ensuring predicted atom counts
    produce m/z consistent with observed/theoretical values.

    NOTE: This loss compares predicted ION m/z (not neutral mass) with target m/z,
    applying ion mass corrections from adduct type when available.
    """

    def __init__(
        self,
        element_masses: torch.Tensor = None,
        ion_correction_vector: torch.Tensor = None,
        weight: float = 0.1,
    ):
        super().__init__()
        if element_masses is None:
            element_masses = torch.tensor([12.0, 1.0078, 15.999, 14.007, 32.065, 30.974])
        self.register_buffer('element_masses', element_masses)

        if ion_correction_vector is None:
            ion_correction_vector = torch.zeros(1)
        self.register_buffer('ion_correction_vector', ion_correction_vector)

        self.weight = weight

    def forward(self, atom_counts: torch.Tensor, peak_mz: torch.Tensor,
                adduct_targets: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            atom_counts: Predicted atom counts, shape (B, N, num_atom_types)
            peak_mz: Target m/z values, shape (B, N)
            adduct_targets: One-hot adduct types, shape (B, N, num_ions). Optional.

        Returns:
            Mass consistency loss
        """
        # Predicted neutral mass from atom counts
        predicted_mass = atom_counts @ self.element_masses  # (B, N)

        # Apply ion correction if adduct type is known
        if adduct_targets is not None and self.ion_correction_vector.numel() > 1:
            ion_corr = adduct_targets.float() @ self.ion_correction_vector.to(adduct_targets.device)
            predicted_mz = predicted_mass + ion_corr.squeeze(-1)  # (B, N)
        else:
            predicted_mz = predicted_mass

        # L1 loss between predicted ion m/z and target m/z
        loss = torch.abs(predicted_mz - peak_mz).mean()

        return loss * self.weight
