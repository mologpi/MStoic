"""Evaluation metrics collection and reporting."""

import re
import torch
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Union

from .formula_correction import correct_formula, spectra_adduct_mass_correction


class MetricsCollector:
    """Collect evaluation metrics incrementally (batch by batch)."""

    def __init__(
        self,
        element_names=None,
        atom_masses: torch.Tensor = None,
        use_mass_correction: bool = True,
        mass_correct_ppm: float = 20.0,
        mass_correct_max_delta: Union[int, List[int]] = None,
        mass_correct_max_h_adjust: int = 10,
        mass_correct_max_total_change: int = 4,
        mass_correct_strategy: str = "full",
        mass_correct_tie_break: str = "l1",
        fp_output_type: str = 'count',
        top_n_formula_errors: int = 10,
        composition_counts: dict = None,
        edge_composition_threshold: float = 0.0,
        top_k_edge_compositions: int = 5,
    ):
        """
        Args:
            ...
            composition_counts: Dict mapping element-set key (e.g. 'CHO') to
                training-set count. Used to split samples into main / edge groups
                and track per-composition accuracy. If None, no composition tracking.
            edge_composition_threshold: Fraction (%) of total training samples
                below which a composition is considered "edge". (e.g. 1.0 = 1%).
            top_k_edge_compositions: Number of top edge compositions (by training
                count) to track individually (default 5).
        """
        self.element_names = element_names or ['C', 'H', 'O', 'N', 'S', 'P']
        self.num_elements = len(self.element_names)
        self.atom_masses = atom_masses
        self.use_mass_correction = use_mass_correction
        self.mass_correct_ppm = mass_correct_ppm
        self.mass_correct_max_h_adjust = mass_correct_max_h_adjust
        self.mass_correct_max_total_change = mass_correct_max_total_change
        self.mass_correct_strategy = mass_correct_strategy
        self.mass_correct_tie_break = mass_correct_tie_break
        self.fp_output_type = fp_output_type
        self.top_n_formula_errors = top_n_formula_errors

        # --- Composition (main / edge) tracking ---
        self._comp_enabled = bool(composition_counts) and edge_composition_threshold > 0
        self._edge_compositions = set()
        self._top_k_edge_list = []
        self._comp_names = self.element_names  # for composition key generation
        if self._comp_enabled:
            total_train = sum(composition_counts.values())
            threshold_count = total_train * edge_composition_threshold / 100
            # Sort edge groups by training count descending
            edge_items = sorted(
                [(k, v) for k, v in composition_counts.items() if v < threshold_count],
                key=lambda x: -x[1],
            )
            self._edge_compositions = {k for k, _ in edge_items}
            self._top_k_edge_list = [k for k, _ in edge_items[:top_k_edge_compositions]]

        # Per-composition accumulators (mirror per-adduct structure)
        self.comp_stats = defaultdict(lambda: {
            'direct_total': 0, 'direct_exact': 0, 'direct_tol1': 0,
            'element_exact': [0] * self.num_elements,
            'element_tol1': [0] * self.num_elements,
            'element_total': [0] * self.num_elements,
            'corrected_total': 0, 'corrected_exact': 0, 'corrected_tol1': 0,
            'corrected_element_exact': [0] * self.num_elements,
            'corrected_element_tol1': [0] * self.num_elements,
            'corrected_element_total': [0] * self.num_elements,
        })
        self.main_total = 0  # total samples in main group
        self.edge_total = 0  # total samples in edge group

        if mass_correct_max_delta is None:
            self.mass_correct_max_delta = []
            for name in self.element_names:
                if name in ('C', 'O', 'N'):
                    self.mass_correct_max_delta.append(2)
                elif name == 'H':
                    self.mass_correct_max_delta.append(0)
                else:
                    self.mass_correct_max_delta.append(1)
        else:
            self.mass_correct_max_delta = mass_correct_max_delta

        # --- Fingerprint / Molecular Encoding metrics ---
        self.fp_samples = 0
        if fp_output_type == 'continuous':
            # Continuous vector metrics (e.g. CDDD 512-dim)
            self.fp_cosine_sum = 0.0
            self.fp_mse_sum = 0.0
            self.fp_cosine_hist = defaultdict(int)
        else:
            # Count-based fingerprint metrics
            self.fp_total_bits = 0
            self.fp_pred_positive = 0
            self.fp_true_positive = 0
            self.fp_actual_positive = 0
            self.fp_hamming_sum = 0
            self.fp_hamming_hist = defaultdict(int)

        # --- Precursor Adduct (all samples with known adduct) ---
        self.precursor_adduct_total = 0
        self.precursor_adduct_top1 = 0
        self.precursor_adduct_top3 = 0

        # --- Precursor Chemical Formula (only on has_fragment_tree=True) ---
        self.precursor_formula_total = 0
        self.precursor_formula_exact = 0
        self.precursor_formula_tol1 = 0
        self.precursor_element_exact = [0] * self.num_elements
        self.precursor_element_tol1 = [0] * self.num_elements
        self.precursor_element_total = [0] * self.num_elements

        # --- Mass-corrected Precursor Formula ---
        self.precursor_formula_corrected_total = 0
        self.precursor_formula_corrected_exact = 0
        self.precursor_formula_corrected_tol1 = 0
        self.precursor_element_corrected_exact = [0] * self.num_elements
        self.precursor_element_corrected_tol1 = [0] * self.num_elements
        self.precursor_element_corrected_total = [0] * self.num_elements

        # --- Fragment Chemical Formula (only explained peaks) ---
        self.fragment_formula_total = 0
        self.fragment_formula_exact = 0
        self.fragment_formula_tol1 = 0
        self.fragment_element_exact = [0] * self.num_elements
        self.fragment_element_tol1 = [0] * self.num_elements
        self.fragment_element_total = [0] * self.num_elements

        # --- Child Adduct (only explained peaks) ---
        self.child_adduct_total = 0
        self.child_adduct_top1 = 0
        self.child_adduct_top3 = 0

        # --- Parent Relation (only on has_fragment_tree=True) ---
        self.parent_total_samples = 0
        self.parent_tp = 0
        self.parent_fp = 0
        self.parent_fn = 0

        # --- Per-adduct precursor formula diagnostics ---
        self.adduct_precursor = defaultdict(lambda: {
            'total': 0,
            'exact': 0,
            'tol1': 0,
            'wrong_elem_abs_sum': 0.0,
            'wrong_elem_count': 0,
            'corrected_total': 0,
            'corrected_exact': 0,
            'corrected_tol1': 0,
            'corrected_wrong_elem_abs_sum': 0.0,
            'corrected_wrong_elem_count': 0,
        })

        # --- Losses ---
        self.loss_sum = 0.0
        self.loss_count = 0
        self.loss_components = defaultdict(float)

        # --- Deficit/surplus formula error patterns (rounded predictions) ---
        # Key: canonical error pattern, e.g. "C-1H+2" means predicted one less C
        # and two more H than the target formula.  Zeros are omitted.
        self.precursor_formula_error_counts = defaultdict(int)
        self.fragment_formula_error_counts = defaultdict(int)

        # --- Raw-prediction error patterns for samples that remain wrong after
        # mass correction.  We record the delta between the ORIGINAL rounded
        # prediction and the target, filtering out samples that mass correction
        # managed to fix.  This shows which error types the corrector cannot fix.
        self.precursor_formula_corrected_still_wrong_counts = defaultdict(int)

        # --- Per-instrument precursor formula ---
        # Same structure as per-adduct accumulators, keyed by instrument category.
        self.instrument_precursor = defaultdict(lambda: {
            'total': 0,
            'exact': 0,
            'tol1': 0,
            'wrong_elem_abs_sum': 0.0,
            'wrong_elem_count': 0,
            'corrected_total': 0,
            'corrected_exact': 0,
            'corrected_tol1': 0,
            'corrected_wrong_elem_abs_sum': 0.0,
            'corrected_wrong_elem_count': 0,
        })

    # -------------------------------------------------------------------
    def _composition_key(self, counts: torch.Tensor) -> str:
        """Return element-set key from integer count vector."""
        return ''.join(sorted(
            self._comp_names[i] for i in range(len(counts))
            if counts[i].item() > 0
        ))

    @staticmethod
    def _formula_delta_key(delta, element_names: List[str]) -> str:
        """Build a canonical deficit/surplus formula string from a count delta.

        Args:
            delta: Long tensor of shape (num_elements,) with ``pred - target``,
                or a Python sequence of integers.
            element_names: List of element symbols.

        Returns:
            A compact string like ``"C-1H+2"`` (omitting unchanged elements).
            Returns empty string if the delta is all zeros (exact match).
        """
        # Accept tensor or Python sequence; avoid per-call .tolist() sync.
        values = delta.tolist() if hasattr(delta, 'tolist') else delta
        parts = []
        for value, name in zip(values, element_names):
            if value == 0:
                continue
            if value > 0:
                parts.append(f"{name}+{value}")
            else:
                parts.append(f"{name}{value}")  # value already negative
        return "".join(parts)

    def _count_formula_errors(
        self,
        pred_counts: torch.Tensor,
        tgt_counts: torch.Tensor,
        exact_mask: torch.Tensor,
        counter: dict,
    ) -> None:
        """Record deficit/surplus patterns for non-exact formula predictions.

        Args:
            pred_counts: Long tensor of shape (M, num_elements), rounded predictions.
            tgt_counts: Long tensor of shape (M, num_elements), rounded targets.
            exact_mask: Bool tensor of shape (M,) indicating exact matches.
            counter: ``defaultdict(int)`` to update in-place.
        """
        error_indices = (~exact_mask).nonzero(as_tuple=True)[0]
        if error_indices.numel() == 0:
            return

        # Convert all deltas to a nested list in one device-to-host transfer
        # to avoid per-sample synchronization overhead on GPU.
        deltas_list = (pred_counts[error_indices] - tgt_counts[error_indices]).tolist()
        for delta in deltas_list:
            key = self._formula_delta_key(delta, self.element_names)
            if key:
                counter[key] += 1

    # -------------------------------------------------------------------
    def update(self, predictions, batch, losses):
        """Update metrics with one batch (vectorized implementation).

        All per-sample/per-element loops have been replaced with PyTorch
        tensor operations to eliminate CPU-GPU synchronization overhead.
        Each code path below performs at most 1-3 .item() calls per batch.

        NOTE on fingerprint evaluation:
        - Fingerprint data is COUNT-based (uint16, values 0-80+), NOT binary.
        - Model is trained with SmoothL1Loss on count values.
        - Evaluation uses rounding (not sigmoid threshold) to get integer predictions.
        - Hamming distance / exact match are computed on rounded counts.
        """
        B = batch['mz'].size(0)

        # --- Losses ---
        total_loss = losses.get('total', 0.0)
        self.loss_sum += total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss
        self.loss_count += 1
        for k, v in losses.items():
            if isinstance(v, torch.Tensor):
                self.loss_components[k] += v.item()
            else:
                self.loss_components[k] += v

        # --- Fingerprint / Molecular Encoding ---
        if ('fingerprint' in predictions and batch.get('fingerprint') is not None
            and batch.get('has_fingerprint') is not None):
            fp_pred = predictions['fingerprint']  # (B, D)
            fp_target = batch['fingerprint'].to(fp_pred.device)  # (B, D)
            mask = batch['has_fingerprint'].to(fp_pred.device)  # (B,)

            if mask.any():
                valid_pred = fp_pred[mask]       # (n_valid, D)
                valid_tgt = fp_target[mask]      # (n_valid, D)
                n_valid = mask.sum().item()
                self.fp_samples += n_valid

                if self.fp_output_type == 'continuous':
                    # Continuous vector metrics (cosine similarity, MSE)
                    # Cosine similarity per sample
                    pred_norm = torch.nn.functional.normalize(valid_pred, dim=1)
                    tgt_norm = torch.nn.functional.normalize(valid_tgt, dim=1)
                    cosine = (pred_norm * tgt_norm).sum(dim=1)  # (n_valid,)
                    cosine = torch.clamp(cosine, -1.0, 1.0)
                    self.fp_cosine_sum += cosine.sum().item()
                    for c in cosine.tolist():
                        # Bin to 0.1 intervals for histogram
                        bin_val = round(c, 1)
                        self.fp_cosine_hist[bin_val] += 1

                    # MSE
                    mse = ((valid_pred - valid_tgt) ** 2).mean(dim=1)  # (n_valid,)
                    self.fp_mse_sum += mse.sum().item()
                else:
                    # Count-based fingerprint metrics
                    # Round predictions to nearest integer (count fingerprint)
                    pred_rounded = torch.round(torch.relu(valid_pred)).long()
                    tgt_int = valid_tgt.long()

                    # Hamming distance: count of dimensions where rounded pred != target
                    hamming = (pred_rounded != tgt_int).sum(dim=1)  # (n_valid,)
                    self.fp_hamming_sum += hamming.sum().item()
                    for h in hamming.tolist():
                        self.fp_hamming_hist[h] += 1

                    self.fp_total_bits += n_valid * fp_pred.size(1)

                    # Precision/recall on NON-ZERO counts (treating count>0 as "positive bit")
                    pred_positive_mask = pred_rounded > 0  # (n_valid, D)
                    tgt_positive_mask = tgt_int > 0        # (n_valid, D)

                    self.fp_pred_positive += pred_positive_mask.sum().item()
                    self.fp_true_positive += (pred_positive_mask & tgt_positive_mask).sum().item()
                    self.fp_actual_positive += tgt_positive_mask.sum().item()

        # --- Precursor Adduct ---
        if 'precursor_adduct_logits' in predictions:
            logits = predictions['precursor_adduct_logits']  # (B, C)
            targets = batch['adduct_index'].to(logits.device)  # (B,)
            mask = batch['adduct_known_mask'].to(logits.device)  # (B,)

            if mask.any():
                top1 = logits.argmax(dim=1)
                top3 = logits.topk(3, dim=1).indices

                n_valid = mask.sum().item()
                self.precursor_adduct_total += n_valid
                self.precursor_adduct_top1 += (top1[mask] == targets[mask]).sum().item()

                valid_top3 = top3[mask]              # (n_valid, 3)
                valid_targets = targets[mask].unsqueeze(1)  # (n_valid, 1)
                self.precursor_adduct_top3 += (valid_top3 == valid_targets).any(dim=1).sum().item()

        # ==================================================================
        # Precursor Chemical Formula (including mass-corrected)
        # ==================================================================
        # Evaluated whenever atom_counts + precursor_mask are available,
        # regardless of fragment tree availability.
        #
        # atom_counts at the precursor position can come from:
        #   1. Fragment tree root node (when has_fragment_tree=True)
        #   2. DB formula column fallback (when has_fragment_tree=False,
        #      see SpectrumDataset.__getitem__ lines 973-1008)
        #
        # Previously this was gated on has_fragment_tree=True (ft_mask.any()),
        # which silently dropped all samples without fragment trees — even
        # though precursor formula, adduct, and precursor_mz come from the DB.
        # ==================================================================
        pred_precursor_global = predictions.get('precursor_atom_counts')  # (B, E) — global CLS head
        pred_counts_for_prec = predictions.get('atom_counts')  # (B, N, E) — peak-level (fallback)
        tgt_counts_for_prec = batch.get('atom_counts')
        precursor_mask_for_prec = batch.get('precursor_mask')

        if tgt_counts_for_prec is not None and precursor_mask_for_prec is not None:
            # Determine device from available predictions
            if pred_precursor_global is not None:
                dev = pred_precursor_global.device
            elif pred_counts_for_prec is not None:
                dev = pred_counts_for_prec.device
            else:
                dev = torch.device('cpu')
            tgt_counts_dev = tgt_counts_for_prec.to(dev)
            precursor_mask_dev = precursor_mask_for_prec.to(dev)

            p_indices = precursor_mask_dev.long().argmax(dim=1)  # (B,)
            has_precursor = precursor_mask_dev.any(dim=1)        # (B,)

            if has_precursor.any():
                if pred_precursor_global is not None:
                    pred_p = pred_precursor_global[has_precursor]  # (n, E)
                elif pred_counts_for_prec is not None:
                    pred_p = pred_counts_for_prec[has_precursor, p_indices[has_precursor]]  # (n, E)
                else:
                    pred_p = None
                tgt_p = tgt_counts_dev[has_precursor, p_indices[has_precursor]]    # (n, E)

                if pred_p is not None:
                    # Only count samples with non-zero target formula
                    non_zero = tgt_p.sum(dim=1) > 0  # (n,)
                    if non_zero.any():
                        pred_p_valid = pred_p[non_zero]  # (m, E)
                        tgt_p_valid = tgt_p[non_zero]    # (m, E)
                        m = pred_p_valid.size(0)
                        self.precursor_formula_total += m

                        # Round to nearest integer for discrete atom counts
                        pred_p_rounded = torch.round(pred_p_valid)
                        tgt_p_rounded = torch.round(tgt_p_valid)

                        element_active = (tgt_p_rounded > 0) | (pred_p_rounded > 0)  # (m, E)
                        diffs = (pred_p_rounded - tgt_p_rounded).abs()               # (m, E)

                        exact_per_elem = (diffs == 0) & element_active
                        tol1_per_elem = (diffs <= 1) & element_active

                        active_counts = element_active.sum(dim=0)        # (E,)
                        exact_counts = exact_per_elem.sum(dim=0)         # (E,)
                        tol1_counts = tol1_per_elem.sum(dim=0)           # (E,)

                        for e in range(self.num_elements):
                            ac = active_counts[e].item()
                            if ac > 0:
                                self.precursor_element_total[e] += ac
                                self.precursor_element_exact[e] += exact_counts[e].item()
                                self.precursor_element_tol1[e] += tol1_counts[e].item()

                        exact_per_sample = (exact_per_elem | ~element_active).all(dim=1)
                        tol1_per_sample = (tol1_per_elem | ~element_active).all(dim=1)

                        # Deficit/surplus formula error patterns
                        self._count_formula_errors(
                            pred_p_rounded.long(), tgt_p_rounded.long(), exact_per_sample,
                            self.precursor_formula_error_counts,
                        )

                        self.precursor_formula_exact += exact_per_sample.sum().item()
                        self.precursor_formula_tol1 += tol1_per_sample.sum().item()

                        # --- Per-composition (main/edge) accumulation ---
                        if self._comp_enabled:
                            for i in range(m):
                                comp = self._composition_key(tgt_p_rounded[i])
                                stats = self.comp_stats[comp]
                                stats['direct_total'] += 1
                                if exact_per_sample[i]:
                                    stats['direct_exact'] += 1
                                if tol1_per_sample[i]:
                                    stats['direct_tol1'] += 1
                                for e in range(self.num_elements):
                                    if element_active[i, e]:
                                        stats['element_total'][e] += 1
                                        if exact_per_elem[i, e]:
                                            stats['element_exact'][e] += 1
                                        if tol1_per_elem[i, e]:
                                            stats['element_tol1'][e] += 1
                                if comp in self._edge_compositions:
                                    self.edge_total += 1
                                else:
                                    self.main_total += 1

                        # Map back to batch indices for per-adduct slicing and correction
                        valid_indices = torch.where(has_precursor)[0]  # (n,)
                        selected_indices = valid_indices[non_zero]      # (m,)
                        adduct_list = batch.get('adduct')
                        # Slice per-adduct metrics by the ORIGINAL adduct form
                        # (as in the DB, before any adduct transform). The mass
                        # correction below still uses the (possibly transformed)
                        # 'adduct', because precursor_mz was transformed with it.
                        orig_adduct_list = batch.get('original_adduct') or adduct_list
                        if adduct_list is not None:
                            selected_adducts = [adduct_list[i] for i in selected_indices.tolist()]
                        else:
                            selected_adducts = None
                        if orig_adduct_list is not None:
                            selected_orig_adducts = [
                                orig_adduct_list[i] for i in selected_indices.tolist()]
                        else:
                            selected_orig_adducts = None

                        if selected_orig_adducts is not None:
                            self._accumulate_per_adduct_direct(
                                pred_p_rounded, tgt_p_rounded,
                                exact_per_sample, tol1_per_sample,
                                diffs, element_active, selected_orig_adducts,
                            )

                        # --- Per-instrument accumulation ---
                        instrument_list = batch.get('instrument_types')
                        if instrument_list is not None:
                            selected_instruments = [instrument_list[i] for i in selected_indices.tolist()]
                            self._accumulate_per_instrument_direct(
                                pred_p_rounded, tgt_p_rounded,
                                exact_per_sample, tol1_per_sample,
                                diffs, element_active, selected_instruments,
                            )

                        # --- Mass-corrected precursor formula ---
                        if (self.use_mass_correction and self.atom_masses is not None
                            and batch.get('precursor_mz') is not None
                            and selected_adducts is not None):

                            precursor_mz_list = batch['precursor_mz'][selected_indices.cpu()].to(pred_p_valid.device)

                            neutral_masses = torch.zeros(m, device=pred_p_valid.device)
                            known_mask = torch.zeros(m, dtype=torch.bool, device=pred_p_valid.device)
                            for i, (pmz, adduct) in enumerate(zip(precursor_mz_list, selected_adducts)):
                                corr = spectra_adduct_mass_correction(adduct)
                                if pmz > 0 and adduct:
                                    neutral_masses[i] = pmz - corr
                                    known_mask[i] = True

                            if known_mask.any():
                                pred_p_corrected = correct_formula(
                                    pred_p_valid[known_mask],  # raw float predictions
                                    neutral_masses[known_mask],
                                    self.atom_masses.to(pred_p_valid.device),
                                    self.element_names,
                                    strategy=self.mass_correct_strategy,
                                    tie_break=self.mass_correct_tie_break,
                                    max_delta=self.mass_correct_max_delta,
                                    mass_tol=self.mass_correct_ppm,
                                    max_h_adjust=self.mass_correct_max_h_adjust,
                                    max_total_change=self.mass_correct_max_total_change,
                                ).float()

                                self.precursor_formula_corrected_total += known_mask.sum().item()

                                tgt_p_known = tgt_p_rounded[known_mask]
                                element_active_c = (tgt_p_known > 0) | (pred_p_corrected > 0)
                                diffs_c = (pred_p_corrected - tgt_p_known).abs()

                                exact_per_elem_c = (diffs_c == 0) & element_active_c
                                tol1_per_elem_c = (diffs_c <= 1) & element_active_c

                                active_counts_c = element_active_c.sum(dim=0)
                                exact_counts_c = exact_per_elem_c.sum(dim=0)
                                tol1_counts_c = tol1_per_elem_c.sum(dim=0)

                                for e in range(self.num_elements):
                                    ac = active_counts_c[e].item()
                                    if ac > 0:
                                        self.precursor_element_corrected_total[e] += ac
                                        self.precursor_element_corrected_exact[e] += exact_counts_c[e].item()
                                        self.precursor_element_corrected_tol1[e] += tol1_counts_c[e].item()

                                exact_per_sample_c = (exact_per_elem_c | ~element_active_c).all(dim=1)
                                tol1_per_sample_c = (tol1_per_elem_c | ~element_active_c).all(dim=1)
                                self.precursor_formula_corrected_exact += exact_per_sample_c.sum().item()
                                self.precursor_formula_corrected_tol1 += tol1_per_sample_c.sum().item()

                                # Per-composition accumulation for corrected formula
                                if self._comp_enabled:
                                    mc = known_mask.sum().item()
                                    for i in range(mc):
                                        comp = self._composition_key(tgt_p_known[i])
                                        stats = self.comp_stats[comp]
                                        stats['corrected_total'] += 1
                                        if exact_per_sample_c[i]:
                                            stats['corrected_exact'] += 1
                                        if tol1_per_sample_c[i]:
                                            stats['corrected_tol1'] += 1
                                        for e in range(self.num_elements):
                                            if element_active_c[i, e]:
                                                stats['corrected_element_total'][e] += 1
                                                if exact_per_elem_c[i, e]:
                                                    stats['corrected_element_exact'][e] += 1
                                                if tol1_per_elem_c[i, e]:
                                                    stats['corrected_element_tol1'][e] += 1

                                # Error patterns of the ORIGINAL rounded prediction for
                                # samples that mass correction could NOT fix.  This filters
                                # out the cases the corrector rescued and reveals which
                                # raw-prediction error types are fundamentally hard.
                                self._count_formula_errors(
                                    pred_p_rounded[known_mask].long(), tgt_p_known.long(),
                                    exact_per_sample_c,
                                    self.precursor_formula_corrected_still_wrong_counts,
                                )

                                self._accumulate_per_adduct_corrected(
                                    pred_p_corrected, tgt_p_known,
                                    exact_per_sample_c, tol1_per_sample_c,
                                    diffs_c, element_active_c,
                                    selected_orig_adducts, known_mask,
                                )

                                # Per-instrument corrected accumulation
                                if instrument_list is not None:
                                    selected_instruments = [instrument_list[i] for i in selected_indices.tolist()]
                                    self._accumulate_per_instrument_corrected(
                                        pred_p_corrected, tgt_p_known,
                                        exact_per_sample_c, tol1_per_sample_c,
                                        diffs_c, element_active_c,
                                        selected_instruments, known_mask,
                                    )

        # ==================================================================
        # Fragment-level metrics (require fragment tree data)
        # ==================================================================
        # Fragment formula, child adduct, and parent relation genuinely
        # require fragment tree annotations — they are NOT available from
        # the DB formula fallback (which only provides precursor formula).
        # ==================================================================
        if batch.get('has_fragment_tree') is not None:
            pred_counts = predictions.get('atom_counts')  # (B, N, E) — peak-level
            tgt_counts = batch.get('atom_counts')
            explained = batch.get('explained_peak_mask')

            if pred_counts is not None and tgt_counts is not None and explained is not None:
                tgt_counts = tgt_counts.to(pred_counts.device)
                explained = explained.to(pred_counts.device)

                # --- Fragment formulas ---
                # Only count peaks from samples that actually have fragment trees.
                # DB fallback sets explained_peak_mask=1 at precursor position for
                # non-FT samples; those should only count toward precursor formula,
                # not fragment formula.
                has_ft = batch['has_fragment_tree'].to(explained.device)  # (B,)
                valid_frag = explained.bool() & has_ft.unsqueeze(1)  # (B, N)
                if valid_frag.any():
                    sample_idx, peak_idx = valid_frag.nonzero(as_tuple=True)  # (M,), (M,)
                    pred_f = pred_counts[sample_idx, peak_idx]  # (M, E)
                    tgt_f = tgt_counts[sample_idx, peak_idx]    # (M, E)

                    non_zero = tgt_f.sum(dim=1) > 0  # (M,)
                    if non_zero.any():
                        pred_f = pred_f[non_zero]  # (m, E)
                        tgt_f = tgt_f[non_zero]    # (m, E)
                        m = pred_f.size(0)
                        self.fragment_formula_total += m

                        # Round to nearest integer for discrete atom counts
                        pred_f = torch.round(pred_f)
                        tgt_f = torch.round(tgt_f)

                        element_active = (tgt_f > 0) | (pred_f > 0)  # (m, E)
                        diffs = (pred_f - tgt_f).abs()               # (m, E)

                        exact_per_elem = (diffs == 0) & element_active
                        tol1_per_elem = (diffs <= 1) & element_active

                        active_counts = element_active.sum(dim=0)
                        exact_counts = exact_per_elem.sum(dim=0)
                        tol1_counts = tol1_per_elem.sum(dim=0)

                        for e in range(self.num_elements):
                            ac = active_counts[e].item()
                            if ac > 0:
                                self.fragment_element_total[e] += ac
                                self.fragment_element_exact[e] += exact_counts[e].item()
                                self.fragment_element_tol1[e] += tol1_counts[e].item()

                        exact_per_sample = (exact_per_elem | ~element_active).all(dim=1)
                        tol1_per_sample = (tol1_per_elem | ~element_active).all(dim=1)

                        # Deficit/surplus formula error patterns
                        self._count_formula_errors(
                            pred_f.long(), tgt_f.long(), exact_per_sample,
                            self.fragment_formula_error_counts,
                        )

                        self.fragment_formula_exact += exact_per_sample.sum().item()
                        self.fragment_formula_tol1 += tol1_per_sample.sum().item()

        # --- Child Adduct ---
        if 'adduct_logits' in predictions:
            logits = predictions['adduct_logits']  # (B, N, C)
            targets = batch['adduct_targets'].to(logits.device)  # (B, N, C)
            explained = batch['explained_peak_mask'].to(logits.device)  # (B, N)

            if explained.bool().any():
                sample_idx, peak_idx = explained.nonzero(as_tuple=True)  # (M,), (M,)
                tgt_onehot = targets[sample_idx, peak_idx]   # (M, C)
                logits_valid = logits[sample_idx, peak_idx]  # (M, C)

                non_zero = tgt_onehot.sum(dim=1) > 0  # (M,)
                if non_zero.any():
                    tgt_onehot = tgt_onehot[non_zero]    # (m, C)
                    logits_valid = logits_valid[non_zero]  # (m, C)
                    m = tgt_onehot.size(0)
                    self.child_adduct_total += m

                    tgt_cls = tgt_onehot.argmax(dim=1)      # (m,)
                    pred_top1 = logits_valid.argmax(dim=1)  # (m,)
                    pred_top3 = logits_valid.topk(3, dim=1).indices  # (m, 3)

                    self.child_adduct_top1 += (pred_top1 == tgt_cls).sum().item()
                    self.child_adduct_top3 += (pred_top3 == tgt_cls.unsqueeze(1)).any(dim=1).sum().item()

        # --- Parent Relation ---
        if 'parent_probs' in predictions and batch.get('has_fragment_tree') is not None:
            pred = predictions['parent_probs']  # (B, N, N)
            tgt = batch['parent_targets'].to(pred.device)  # (B, N, N)
            has_ft = batch['has_fragment_tree'].to(pred.device)  # (B,)

            valid_mask = has_ft.bool()
            if valid_mask.any():
                n_valid = valid_mask.sum().item()
                self.parent_total_samples += n_valid

                pred_valid = pred[valid_mask]  # (n, N, N)
                tgt_valid = tgt[valid_mask]    # (n, N, N)

                # Apply explained_peak_mask to align metrics with loss:
                # only count pairs where BOTH peaks are explained.
                explained_mask = batch.get('explained_peak_mask')
                if explained_mask is not None:
                    exp_mask = explained_mask.to(pred.device)[valid_mask]  # (n, N)
                    mask_2d = exp_mask.unsqueeze(2) * exp_mask.unsqueeze(1)  # (n, N, N)
                    pred_valid = pred_valid * mask_2d
                    tgt_valid = tgt_valid * mask_2d

                pred_bin = (pred_valid > 0).float()
                self.parent_tp += ((pred_bin > 0.5) & (tgt_valid > 0.5)).sum().item()
                self.parent_fp += ((pred_bin > 0.5) & (tgt_valid < 0.5)).sum().item()
                self.parent_fn += ((pred_bin < 0.5) & (tgt_valid > 0.5)).sum().item()

    # -------------------------------------------------------------------
    def finalize(self):
        """Compute final metrics from accumulated statistics."""
        metrics = {}

        # --- Losses ---
        if self.loss_count > 0:
            metrics['loss/total'] = self.loss_sum / self.loss_count
            for k, v in self.loss_components.items():
                metrics[f'loss/{k}'] = v / self.loss_count

        # --- Fingerprint / Molecular Encoding ---
        if self.fp_samples > 0:
            metrics['fp/samples'] = self.fp_samples
            if self.fp_output_type == 'continuous':
                metrics['fp/cosine_mean'] = self.fp_cosine_sum / self.fp_samples
                metrics['fp/mse'] = self.fp_mse_sum / self.fp_samples
            else:
                metrics['fp/hamming_mean'] = self.fp_hamming_sum / self.fp_samples
                metrics['fp/precision'] = self.fp_true_positive / max(self.fp_pred_positive, 1)
                metrics['fp/recall'] = self.fp_true_positive / max(self.fp_actual_positive, 1)
                p = metrics['fp/precision']
                r = metrics['fp/recall']
                metrics['fp/f1'] = 2 * p * r / max(p + r, 1e-8)

        # --- Precursor Adduct ---
        if self.precursor_adduct_total > 0:
            metrics['precursor_adduct/top1_acc'] = self.precursor_adduct_top1 / self.precursor_adduct_total
            metrics['precursor_adduct/top3_acc'] = self.precursor_adduct_top3 / self.precursor_adduct_total
            metrics['precursor_adduct/samples'] = self.precursor_adduct_total

        # --- Precursor Formula ---
        if self.precursor_formula_total > 0:
            metrics['precursor_formula/exact_match'] = self.precursor_formula_exact / self.precursor_formula_total
            metrics['precursor_formula/tol1_match'] = self.precursor_formula_tol1 / self.precursor_formula_total
            metrics['precursor_formula/samples'] = self.precursor_formula_total
            for e, name in enumerate(self.element_names):
                if self.precursor_element_total[e] > 0:
                    metrics[f'precursor_formula/element_{name}_exact'] = self.precursor_element_exact[e] / self.precursor_element_total[e]
                    metrics[f'precursor_formula/element_{name}_tol1'] = self.precursor_element_tol1[e] / self.precursor_element_total[e]
            # Top deficit/surplus error patterns
            for i, (pattern, count) in enumerate(self.get_top_formula_errors(mode='precursor'), start=1):
                metrics[f'precursor_formula/error_pattern_{i:02d}'] = count
                metrics[f'precursor_formula/error_pattern_{i:02d}_name'] = pattern

        # --- Mass-corrected Precursor Formula ---
        if self.precursor_formula_corrected_total > 0:
            metrics['precursor_formula_corrected/exact_match'] = self.precursor_formula_corrected_exact / self.precursor_formula_corrected_total
            metrics['precursor_formula_corrected/tol1_match'] = self.precursor_formula_corrected_tol1 / self.precursor_formula_corrected_total
            metrics['precursor_formula_corrected/samples'] = self.precursor_formula_corrected_total
            for e, name in enumerate(self.element_names):
                if self.precursor_element_corrected_total[e] > 0:
                    metrics[f'precursor_formula_corrected/element_{name}_exact'] = self.precursor_element_corrected_exact[e] / self.precursor_element_corrected_total[e]
                    metrics[f'precursor_formula_corrected/element_{name}_tol1'] = self.precursor_element_corrected_tol1[e] / self.precursor_element_corrected_total[e]
            # Top raw-prediction error patterns among samples that stayed wrong after correction
            for i, (pattern, count) in enumerate(
                self.get_top_formula_errors(mode='corrected_still_wrong'), start=1
            ):
                metrics[f'precursor_formula_corrected_still_wrong/error_pattern_{i:02d}'] = count
                metrics[f'precursor_formula_corrected_still_wrong/error_pattern_{i:02d}_name'] = pattern

        # --- Per-adduct Precursor Formula diagnostics ---
        for adduct, st in self.adduct_precursor.items():
            key = self._sanitize_adduct_key(adduct)
            if st['total'] > 0:
                metrics[f'precursor_formula/adduct_{key}/exact_match'] = st['exact'] / st['total']
                metrics[f'precursor_formula/adduct_{key}/tol1_match'] = st['tol1'] / st['total']
                metrics[f'precursor_formula/adduct_{key}/samples'] = st['total']
                if st['wrong_elem_count'] > 0:
                    metrics[f'precursor_formula/adduct_{key}/wrong_elem_mae'] = st['wrong_elem_abs_sum'] / st['wrong_elem_count']
            if st['corrected_total'] > 0:
                metrics[f'precursor_formula_corrected/adduct_{key}/exact_match'] = st['corrected_exact'] / st['corrected_total']
                metrics[f'precursor_formula_corrected/adduct_{key}/tol1_match'] = st['corrected_tol1'] / st['corrected_total']
                metrics[f'precursor_formula_corrected/adduct_{key}/samples'] = st['corrected_total']
                if st['corrected_wrong_elem_count'] > 0:
                    metrics[f'precursor_formula_corrected/adduct_{key}/wrong_elem_mae'] = st['corrected_wrong_elem_abs_sum'] / st['corrected_wrong_elem_count']

        # --- Per-instrument Precursor Formula diagnostics ---
        for inst, st in self.instrument_precursor.items():
            key = inst  # 'orbitrap', 'qtof', 'other' — already safe names
            if st['total'] > 0:
                metrics[f'precursor_formula/instrument_{key}/exact_match'] = st['exact'] / st['total']
                metrics[f'precursor_formula/instrument_{key}/tol1_match'] = st['tol1'] / st['total']
                metrics[f'precursor_formula/instrument_{key}/samples'] = st['total']
                if st['wrong_elem_count'] > 0:
                    metrics[f'precursor_formula/instrument_{key}/wrong_elem_mae'] = st['wrong_elem_abs_sum'] / st['wrong_elem_count']
            if st['corrected_total'] > 0:
                metrics[f'precursor_formula_corrected/instrument_{key}/exact_match'] = st['corrected_exact'] / st['corrected_total']
                metrics[f'precursor_formula_corrected/instrument_{key}/tol1_match'] = st['corrected_tol1'] / st['corrected_total']
                metrics[f'precursor_formula_corrected/instrument_{key}/samples'] = st['corrected_total']
                if st['corrected_wrong_elem_count'] > 0:
                    metrics[f'precursor_formula_corrected/instrument_{key}/wrong_elem_mae'] = st['corrected_wrong_elem_abs_sum'] / st['corrected_wrong_elem_count']

        # --- Per-composition Precursor Formula (main / edge) ---
        if self._comp_enabled and self.main_total + self.edge_total > 0:
            # Main / edge aggregate
            for group, label in [(True, 'main'), (False, 'edge')]:
                comps = (self._edge_compositions if label == 'edge'
                         else set(self.comp_stats) - self._edge_compositions)
                total = sum(self.comp_stats[c]['direct_total'] for c in comps)
                if total == 0:
                    continue
                exact = sum(self.comp_stats[c]['direct_exact'] for c in comps)
                tol1 = sum(self.comp_stats[c]['direct_tol1'] for c in comps)
                corr_total = sum(self.comp_stats[c]['corrected_total'] for c in comps)
                corr_exact = sum(self.comp_stats[c]['corrected_exact'] for c in comps)
                corr_tol1 = sum(self.comp_stats[c]['corrected_tol1'] for c in comps)
                metrics[f'precursor_formula/{label}/exact_match'] = exact / total
                metrics[f'precursor_formula/{label}/tol1_match'] = tol1 / total
                metrics[f'precursor_formula/{label}/samples'] = total
                if corr_total > 0:
                    metrics[f'precursor_formula_corrected/{label}/exact_match'] = corr_exact / corr_total
                    metrics[f'precursor_formula_corrected/{label}/tol1_match'] = corr_tol1 / corr_total
                    metrics[f'precursor_formula_corrected/{label}/samples'] = corr_total
                # Per-element
                for e, name in enumerate(self.element_names):
                    et = sum(self.comp_stats[c]['element_total'][e] for c in comps)
                    if et > 0:
                        ee = sum(self.comp_stats[c]['element_exact'][e] for c in comps)
                        e1 = sum(self.comp_stats[c]['element_tol1'][e] for c in comps)
                        metrics[f'precursor_formula/{label}/element_{name}_exact'] = ee / et
                        metrics[f'precursor_formula/{label}/element_{name}_tol1'] = e1 / et
                    cet = sum(self.comp_stats[c]['corrected_element_total'][e] for c in comps)
                    if cet > 0:
                        cee = sum(self.comp_stats[c]['corrected_element_exact'][e] for c in comps)
                        ce1 = sum(self.comp_stats[c]['corrected_element_tol1'][e] for c in comps)
                        metrics[f'precursor_formula_corrected/{label}/element_{name}_exact'] = cee / cet
                        metrics[f'precursor_formula_corrected/{label}/element_{name}_tol1'] = ce1 / cet

            # Per top-k edge compositions
            for comp in self._top_k_edge_list:
                st = self.comp_stats[comp]
                if st['direct_total'] == 0:
                    continue
                key = comp
                metrics[f'precursor_formula/comp_{key}/exact_match'] = st['direct_exact'] / st['direct_total']
                metrics[f'precursor_formula/comp_{key}/tol1_match'] = st['direct_tol1'] / st['direct_total']
                metrics[f'precursor_formula/comp_{key}/samples'] = st['direct_total']
                if st['corrected_total'] > 0:
                    metrics[f'precursor_formula_corrected/comp_{key}/exact_match'] = st['corrected_exact'] / st['corrected_total']
                    metrics[f'precursor_formula_corrected/comp_{key}/tol1_match'] = st['corrected_tol1'] / st['corrected_total']
                    metrics[f'precursor_formula_corrected/comp_{key}/samples'] = st['corrected_total']
                for e, name in enumerate(self.element_names):
                    if st['element_total'][e] > 0:
                        metrics[f'precursor_formula/comp_{key}/element_{name}_exact'] = st['element_exact'][e] / st['element_total'][e]
                    if st['corrected_element_total'][e] > 0:
                        metrics[f'precursor_formula_corrected/comp_{key}/element_{name}_exact'] = st['corrected_element_exact'][e] / st['corrected_element_total'][e]

        # --- Fragment Formula ---
        if self.fragment_formula_total > 0:
            metrics['fragment_formula/exact_match'] = self.fragment_formula_exact / self.fragment_formula_total
            metrics['fragment_formula/tol1_match'] = self.fragment_formula_tol1 / self.fragment_formula_total
            metrics['fragment_formula/samples'] = self.fragment_formula_total
            for e, name in enumerate(self.element_names):
                if self.fragment_element_total[e] > 0:
                    metrics[f'fragment_formula/element_{name}_exact'] = self.fragment_element_exact[e] / self.fragment_element_total[e]
                    metrics[f'fragment_formula/element_{name}_tol1'] = self.fragment_element_tol1[e] / self.fragment_element_total[e]
            # Top deficit/surplus error patterns
            for i, (pattern, count) in enumerate(self.get_top_formula_errors(mode='fragment'), start=1):
                metrics[f'fragment_formula/error_pattern_{i:02d}'] = count
                metrics[f'fragment_formula/error_pattern_{i:02d}_name'] = pattern

        # --- Child Adduct ---
        if self.child_adduct_total > 0:
            metrics['child_adduct/top1_acc'] = self.child_adduct_top1 / self.child_adduct_total
            metrics['child_adduct/top3_acc'] = self.child_adduct_top3 / self.child_adduct_total
            metrics['child_adduct/samples'] = self.child_adduct_total

        # --- Parent Relation ---
        if self.parent_total_samples > 0:
            precision = self.parent_tp / max(self.parent_tp + self.parent_fp, 1)
            recall = self.parent_tp / max(self.parent_tp + self.parent_fn, 1)
            metrics['parent/precision'] = precision
            metrics['parent/recall'] = recall
            metrics['parent/f1'] = 2 * precision * recall / max(precision + recall, 1e-8)
            metrics['parent/samples'] = self.parent_total_samples

        return metrics

    def get_histogram(self):
        """Return fingerprint evaluation histogram data."""
        if self.fp_output_type == 'continuous':
            return dict(self.fp_cosine_hist)
        return dict(self.fp_hamming_hist)

    def get_top_formula_errors(self, n: Optional[int] = None, mode: str = 'precursor'):
        """Return the top N deficit/surplus formula error patterns.

        Args:
            n: Number of top patterns to return. If None, uses
                ``self.top_n_formula_errors``.
            mode: 'precursor', 'fragment', or 'corrected_still_wrong'.
                'corrected_still_wrong' returns patterns for the original
                rounded predictions on samples that mass correction failed to fix.

        Returns:
            List of ``(pattern, count)`` tuples sorted by count descending.
        """
        if mode not in ('precursor', 'fragment', 'corrected_still_wrong'):
            raise ValueError(
                f"mode must be 'precursor', 'fragment', or 'corrected_still_wrong', "
                f"got {mode!r}"
            )
        if n is None:
            n = self.top_n_formula_errors
        if mode == 'precursor':
            counter = self.precursor_formula_error_counts
        elif mode == 'fragment':
            counter = self.fragment_formula_error_counts
        else:
            counter = self.precursor_formula_corrected_still_wrong_counts
        items = sorted(counter.items(), key=lambda x: x[1], reverse=True)
        return items[:n]

    # -------------------------------------------------------------------
    # Per-adduct helpers
    # -------------------------------------------------------------------
    @staticmethod
    def _sanitize_adduct_key(adduct: str) -> str:
        """Create a TensorBoard/JSON-safe key from an adduct string.

        Preserves plus/minus semantics so e.g. [M+H]+ and [M-H]- do not
        collide after sanitization.
        """
        key = adduct.strip()
        key = key.replace('+', 'plus').replace('-', 'minus')
        key = re.sub(r'[^A-Za-z0-9]+', '_', key)
        return key.strip('_')

    def _accumulate_per_adduct_direct(self, pred_p_rounded, tgt_p_rounded,
                                      exact_per_sample, tol1_per_sample,
                                      diffs, element_active, adduct_list):
        """Update per-adduct direct (raw) precursor formula statistics."""
        exact_arr = exact_per_sample.cpu()
        tol1_arr = tol1_per_sample.cpu()
        diffs_cpu = diffs.cpu()
        active_cpu = element_active.cpu()

        for i, adduct in enumerate(adduct_list):
            st = self.adduct_precursor[adduct]
            st['total'] += 1
            st['exact'] += int(exact_arr[i].item())
            st['tol1'] += int(tol1_arr[i].item())
            if not exact_arr[i].item():
                active = active_cpu[i]
                if active.any():
                    st['wrong_elem_abs_sum'] += float(diffs_cpu[i][active].sum().item())
                    st['wrong_elem_count'] += int(active.sum().item())

    def _accumulate_per_adduct_corrected(self, pred_p_corrected, tgt_p_known,
                                         exact_per_sample_c, tol1_per_sample_c,
                                         diffs_c, element_active_c,
                                         adduct_list, known_mask):
        """Update per-adduct mass-corrected precursor formula statistics."""
        exact_arr = exact_per_sample_c.cpu()
        tol1_arr = tol1_per_sample_c.cpu()
        diffs_cpu = diffs_c.cpu()
        active_cpu = element_active_c.cpu()
        known_cpu = known_mask.cpu()

        ki = 0
        for i, adduct in enumerate(adduct_list):
            if not known_cpu[i].item():
                continue
            st = self.adduct_precursor[adduct]
            st['corrected_total'] += 1
            st['corrected_exact'] += int(exact_arr[ki].item())
            st['corrected_tol1'] += int(tol1_arr[ki].item())
            if not exact_arr[ki].item():
                active = active_cpu[ki]
                if active.any():
                    st['corrected_wrong_elem_abs_sum'] += float(diffs_cpu[ki][active].sum().item())
                    st['corrected_wrong_elem_count'] += int(active.sum().item())
            ki += 1

    def _accumulate_per_instrument_direct(self, pred_p_rounded, tgt_p_rounded,
                                           exact_per_sample, tol1_per_sample,
                                           diffs, element_active, instrument_list):
        """Update per-instrument direct precursor formula statistics."""
        exact_arr = exact_per_sample.cpu()
        tol1_arr = tol1_per_sample.cpu()
        diffs_cpu = diffs.cpu()
        active_cpu = element_active.cpu()

        for i, inst in enumerate(instrument_list):
            st = self.instrument_precursor[inst]
            st['total'] += 1
            st['exact'] += int(exact_arr[i].item())
            st['tol1'] += int(tol1_arr[i].item())
            if not exact_arr[i].item():
                active = active_cpu[i]
                if active.any():
                    st['wrong_elem_abs_sum'] += float(diffs_cpu[i][active].sum().item())
                    st['wrong_elem_count'] += int(active.sum().item())

    def _accumulate_per_instrument_corrected(self, pred_p_corrected, tgt_p_known,
                                              exact_per_sample_c, tol1_per_sample_c,
                                              diffs_c, element_active_c,
                                              instrument_list, known_mask):
        """Update per-instrument mass-corrected precursor formula statistics."""
        exact_arr = exact_per_sample_c.cpu()
        tol1_arr = tol1_per_sample_c.cpu()
        diffs_cpu = diffs_c.cpu()
        active_cpu = element_active_c.cpu()
        known_cpu = known_mask.cpu()

        ki = 0
        for i, inst in enumerate(instrument_list):
            if not known_cpu[i].item():
                continue
            st = self.instrument_precursor[inst]
            st['corrected_total'] += 1
            st['corrected_exact'] += int(exact_arr[ki].item())
            st['corrected_tol1'] += int(tol1_arr[ki].item())
            if not exact_arr[ki].item():
                active = active_cpu[ki]
                if active.any():
                    st['corrected_wrong_elem_abs_sum'] += float(diffs_cpu[ki][active].sum().item())
                    st['corrected_wrong_elem_count'] += int(active.sum().item())
            ki += 1


def _collect_adduct_metrics(metrics):
    """Return a sorted list of (adduct_key, info_dict) from per-adduct metrics."""
    adducts = {}
    pattern = re.compile(r'^precursor_formula/adduct_([^/]+)/samples$')
    for key, value in metrics.items():
        m = pattern.match(key)
        if m:
            adduct_key = m.group(1)
            base_direct = f'precursor_formula/adduct_{adduct_key}'
            base_corr = f'precursor_formula_corrected/adduct_{adduct_key}'
            adducts[adduct_key] = {
                'samples': value,
                'direct_exact': metrics.get(f'{base_direct}/exact_match', 0.0),
                'direct_tol1': metrics.get(f'{base_direct}/tol1_match', 0.0),
                'direct_wrong_mae': metrics.get(f'{base_direct}/wrong_elem_mae', float('nan')),
                'corr_samples': metrics.get(f'{base_corr}/samples', 0),
                'corr_exact': metrics.get(f'{base_corr}/exact_match', 0.0),
                'corr_tol1': metrics.get(f'{base_corr}/tol1_match', 0.0),
                'corr_wrong_mae': metrics.get(f'{base_corr}/wrong_elem_mae', float('nan')),
            }
    # Sort by number of samples descending
    return sorted(adducts.items(), key=lambda x: x[1]['samples'], reverse=True)


def _collect_instrument_metrics(metrics):
    """Return a sorted list of (instrument_key, info_dict) from per-instrument metrics."""
    instruments = {}
    pattern = re.compile(r'^precursor_formula/instrument_([^/]+)/samples$')
    for key, value in metrics.items():
        m = pattern.match(key)
        if m:
            inst_key = m.group(1)
            base_direct = f'precursor_formula/instrument_{inst_key}'
            base_corr = f'precursor_formula_corrected/instrument_{inst_key}'
            instruments[inst_key] = {
                'samples': value,
                'direct_exact': metrics.get(f'{base_direct}/exact_match', 0.0),
                'direct_tol1': metrics.get(f'{base_direct}/tol1_match', 0.0),
                'direct_wrong_mae': metrics.get(f'{base_direct}/wrong_elem_mae', float('nan')),
                'corr_samples': metrics.get(f'{base_corr}/samples', 0),
                'corr_exact': metrics.get(f'{base_corr}/exact_match', 0.0),
                'corr_tol1': metrics.get(f'{base_corr}/tol1_match', 0.0),
                'corr_wrong_mae': metrics.get(f'{base_corr}/wrong_elem_mae', float('nan')),
            }
    return sorted(instruments.items(), key=lambda x: x[1]['samples'], reverse=True)


def _collect_formula_error_patterns(metrics, prefix: str, n: int = 10):
    """Collect top N deficit/surplus formula error patterns from metrics dict.

    Args:
        metrics: Metrics dictionary from ``MetricsCollector.finalize()``.
        prefix: 'precursor_formula', 'fragment_formula', or
            'precursor_formula_corrected_still_wrong'.
        n: Max number of patterns to return.

    Returns:
        List of ``(pattern, count)`` tuples sorted by count descending.
    """
    pattern_counts = []
    i = 1
    while i <= n:
        name_key = f'{prefix}/error_pattern_{i:02d}_name'
        count_key = f'{prefix}/error_pattern_{i:02d}'
        if name_key not in metrics or count_key not in metrics:
            break
        pattern_counts.append((metrics[name_key], int(metrics[count_key])))
        i += 1
    return pattern_counts


def print_metrics(metrics, histogram=None, config=None, top_n_formula_errors: int = 10):
    """Pretty-print evaluation metrics.

    Args:
        metrics: Metrics dictionary from ``MetricsCollector.finalize()``.
        histogram: Optional fingerprint histogram dict.
        config: Optional dataset config for element names.
        top_n_formula_errors: Number of top deficit/surplus formula error
            patterns to display (default 10).
    """

    # Losses
    if 'loss/total' in metrics:
        print(f"\n[Losses]")
        print(f"  Total Loss: {metrics['loss/total']:.4f}")
        for k in sorted(metrics):
            if k.startswith('loss/') and k != 'loss/total':
                print(f"  {k:25s}: {metrics[k]:.4f}")

    # Fingerprint / Molecular Encoding
    if 'fp/hamming_mean' in metrics or 'fp/cosine_mean' in metrics:
        print(f"\n[Fingerprint] (n={metrics['fp/samples']})")
        if 'fp/cosine_mean' in metrics:
            print(f"  Cosine Similarity (mean): {metrics['fp/cosine_mean']:.4f}")
            print(f"  MSE:                      {metrics['fp/mse']:.4f}")
        else:
            print(f"  Hamming Distance (mean): {metrics['fp/hamming_mean']:.1f} bits")
            print(f"  Precision:               {metrics['fp/precision']:.4f}")
            print(f"  Recall:                  {metrics['fp/recall']:.4f}")
            print(f"  F1:                      {metrics['fp/f1']:.4f}")

    # Precursor Adduct
    if 'precursor_adduct/top1_acc' in metrics:
        print(f"\n[Precursor Adduct] (n={metrics['precursor_adduct/samples']})")
        print(f"  Top-1 Accuracy: {metrics['precursor_adduct/top1_acc']:.4f}")
        print(f"  Top-3 Accuracy: {metrics['precursor_adduct/top3_acc']:.4f}")

    # Element names for per-element formula accuracy
    element_names = (
        config.get('formulas', {}).get('atom_types', ['C', 'H', 'O', 'N', 'S', 'P'])
        if config else ['C', 'H', 'O', 'N', 'S', 'P']
    )

    # Precursor Formula
    if 'precursor_formula/exact_match' in metrics:
        print(f"\n[Precursor Formula] (n={metrics['precursor_formula/samples']})")
        print(f"  Exact Match:    {metrics['precursor_formula/exact_match']:.4f}")
        print(f"  ±1 Atom Match:  {metrics['precursor_formula/tol1_match']:.4f}")
        for name in element_names:
            k = f'precursor_formula/element_{name}_exact'
            if k in metrics:
                print(f"  Element {name:2s} Exact: {metrics[k]:.4f}  ±1: {metrics.get(k.replace('_exact', '_tol1'), 0):.4f}")
        error_patterns = _collect_formula_error_patterns(metrics, 'precursor_formula', n=top_n_formula_errors)
        if error_patterns:
            print(f"  Top Deficit/Surplus Error Patterns (rounded, no correction):")
            for pattern, count in error_patterns:
                print(f"    {pattern:20s}: {count:6d}")

    # Mass-corrected Precursor Formula
    if 'precursor_formula_corrected/exact_match' in metrics:
        print(f"\n[Precursor Formula (Mass-Corrected)] (n={metrics['precursor_formula_corrected/samples']})")
        print(f"  Exact Match:    {metrics['precursor_formula_corrected/exact_match']:.4f}")
        print(f"  ±1 Atom Match:  {metrics['precursor_formula_corrected/tol1_match']:.4f}")
        for name in element_names:
            k = f'precursor_formula_corrected/element_{name}_exact'
            if k in metrics:
                print(f"  Element {name:2s} Exact: {metrics[k]:.4f}  ±1: {metrics.get(k.replace('_exact', '_tol1'), 0):.4f}")
        still_wrong_patterns = _collect_formula_error_patterns(
            metrics, 'precursor_formula_corrected_still_wrong', n=top_n_formula_errors
        )
        if still_wrong_patterns:
            print(f"  Top Raw-Prediction Error Patterns (correction failed to fix):")
            for pattern, count in still_wrong_patterns:
                print(f"    {pattern:20s}: {count:6d}")

    # Per-adduct precursor formula diagnostics
    adduct_entries = _collect_adduct_metrics(metrics)
    if adduct_entries:
        import math
        def _fmt(x, width=6):
            if isinstance(x, float) and math.isnan(x):
                return '-' * width
            return f"{x:>{width}.3f}"
        print(f"\n[Precursor Formula by Adduct]")
        print(f"  {'Adduct':<22s} {'N':>6s} {'DirEx':>6s} {'DirT1':>6s} {'CorrEx':>6s} {'CorrT1':>6s} {'DirWMAE':>8s} {'CrWMAE':>8s}")
        for adduct_key, info in adduct_entries:
            de = info['direct_exact']
            dt = info['direct_tol1']
            ce = info['corr_exact'] if info['corr_samples'] > 0 else float('nan')
            ct = info['corr_tol1'] if info['corr_samples'] > 0 else float('nan')
            dw = info['direct_wrong_mae']
            cw = info['corr_wrong_mae'] if info['corr_samples'] > 0 else float('nan')
            print(
                f"  {adduct_key:<22s} {info['samples']:>6d} "
                f"{_fmt(de, 6)} {_fmt(dt, 6)} "
                f"{_fmt(ce, 6)} {_fmt(ct, 6)} "
                f"{_fmt(dw, 8)} {_fmt(cw, 8)}"
            )

    # Per-instrument precursor formula diagnostics
    instrument_entries = _collect_instrument_metrics(metrics)
    if instrument_entries:
        import math
        def _fmt_inst(x, width=6):
            if isinstance(x, float) and math.isnan(x):
                return '-' * width
            return f"{x:>{width}.3f}"
        print(f"\n[Precursor Formula by Instrument]")
        print(f"  {'Instrument':<12s} {'N':>6s} {'DirEx':>6s} {'DirT1':>6s} {'CorrEx':>6s} {'CorrT1':>6s}")
        for inst_key, info in instrument_entries:
            de = info['direct_exact']
            dt = info['direct_tol1']
            ce = info['corr_exact'] if info['corr_samples'] > 0 else float('nan')
            ct = info['corr_tol1'] if info['corr_samples'] > 0 else float('nan')
            print(
                f"  {inst_key:<12s} {info['samples']:>6d} "
                f"{_fmt_inst(de, 6)} {_fmt_inst(dt, 6)} "
                f"{_fmt_inst(ce, 6)} {_fmt_inst(ct, 6)}"
            )

    # Fragment Formula
    if 'fragment_formula/exact_match' in metrics:
        print(f"\n[Fragment Formula] (n={metrics['fragment_formula/samples']})")
        print(f"  Exact Match:    {metrics['fragment_formula/exact_match']:.4f}")
        print(f"  ±1 Atom Match:  {metrics['fragment_formula/tol1_match']:.4f}")
        for name in element_names:
            k = f'fragment_formula/element_{name}_exact'
            if k in metrics:
                print(f"  Element {name:2s} Exact: {metrics[k]:.4f}  ±1: {metrics.get(k.replace('_exact', '_tol1'), 0):.4f}")
        error_patterns = _collect_formula_error_patterns(metrics, 'fragment_formula', n=top_n_formula_errors)
        if error_patterns:
            print(f"  Top Deficit/Surplus Error Patterns (rounded, no correction):")
            for pattern, count in error_patterns:
                print(f"    {pattern:20s}: {count:6d}")

    # Child Adduct
    if 'child_adduct/top1_acc' in metrics:
        print(f"\n[Child Adduct] (n={metrics['child_adduct/samples']})")
        print(f"  Top-1 Accuracy: {metrics['child_adduct/top1_acc']:.4f}")
        print(f"  Top-3 Accuracy: {metrics['child_adduct/top3_acc']:.4f}")

    # Parent Relation
    if 'parent/precision' in metrics:
        print(f"\n[Parent Relation] (n={metrics['parent/samples']})")
        print(f"  Precision: {metrics['parent/precision']:.4f}")
        print(f"  Recall:    {metrics['parent/recall']:.4f}")
        print(f"  F1:        {metrics['parent/f1']:.4f}")

    # Histogram
    if histogram:
        if any(isinstance(k, float) for k in histogram.keys()):
            print(f"\n[Fingerprint Cosine Similarity Histogram]")
            for k in sorted(histogram):
                bar = '█' * (histogram[k] // max(1, sum(histogram.values()) // 50))
                print(f"  {k:5.1f}: {histogram[k]:6d} {bar}")
        else:
            print(f"\n[Fingerprint Hamming Distance Histogram]")
            for k in sorted(histogram):
                bar = '█' * (histogram[k] // max(1, sum(histogram.values()) // 50))
                print(f"  {k:4d} bits: {histogram[k]:6d} {bar}")

    print("=" * 60 + "\n")
