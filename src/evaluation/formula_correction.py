"""
Formula correction via mass-constrained combinatorial search.

Core idea (H-exclusion optimization):
- Search over ±delta for K-1 non-H elements.
- Hydrogen is NOT in the search loop; instead, after fixing the other elements,
  compute the exact number of H atoms needed to match the target mass.
- Verify H constraints: non-negative, within max_h_adjust of prediction.
- This keeps search space at (2*max_delta+1)^(K-1) regardless of H adjust limit.
"""

import torch
import itertools
import numpy as np
from typing import Union, List

# ---------------------------------------------------------------------------
# Adduct mass correction (mirrored from data.adduct_normalizer to avoid
# cross-package import issues when src/ is not on sys.path)
# ---------------------------------------------------------------------------
# Neutral 1H atom mass (Da) and electron mass (Da). True proton mass m_p = m_H - m_e.
# _PROTON_MASS is retained only as the neutral H atom mass used in element masses elsewhere;
# below all adduct offsets are exact ion masses (corr = mass(neutral atoms) - z * m_e)
# so target neutral mass M = precursor m/z - corr is exact to electron mass on every adduct.
_H_ATOM_MASS = 1.00782503223
_ELECTRON_MASS = 0.000548579909
_PROTON_TRUE_MASS = _H_ATOM_MASS - _ELECTRON_MASS
_LEGACY_MODE = False

_CORRECTOR_ADDUCT_ION_MASS_OFFSETS = {
    '[M+H]+':           _PROTON_TRUE_MASS,
    '[M-H]-':          -_PROTON_TRUE_MASS,
    '[M+Na]+':          22.98976928 - _ELECTRON_MASS,
    '[M+K]+':           38.96370668 - _ELECTRON_MASS,
    '[M+NH4]+':         14.003074 + 4 * _H_ATOM_MASS - _ELECTRON_MASS,
    '[M+Cl]-':          34.96885268 + _ELECTRON_MASS,
    '[M+HCOOH-H]-':     (_H_ATOM_MASS + 12.0 + 2 * 15.99491462) + _ELECTRON_MASS,
    '[M+CH3COOH-H]-':   (2 * 12.0 + 3 * _H_ATOM_MASS + 2 * 15.99491462) + _ELECTRON_MASS,
    '[M]+':            -_ELECTRON_MASS,
    '[M-C3H6+H]+':     (-3 * 12.0 - 5 * _H_ATOM_MASS) - _ELECTRON_MASS,
}
_SPECTRA_ADDUCT_MASS_CORRECTION = _CORRECTOR_ADDUCT_ION_MASS_OFFSETS


_LEGACY_SPECTRA_ADDUCT_MASS_CORRECTION = {
    '[M+H]+':           _H_ATOM_MASS,
    '[M-H]-':          -_H_ATOM_MASS,
    '[M+Na]+':          22.98976928,
    '[M+K]+':           38.96370668,
    '[M+NH4]+':         14.003074 + 4 * _H_ATOM_MASS,
    '[M+Cl]-':          34.96885268,
    '[M+HCOOH-H]-':     _H_ATOM_MASS + 12.0 + 2 * 15.99491462,
    '[M+CH3COOH-H]-':   2 * 12.0 + 3 * _H_ATOM_MASS + 2 * 15.99491462,
    '[M]+':            -_ELECTRON_MASS,
}


def spectra_adduct_mass_correction(adduct: str, legacy: bool = False) -> float:
    """Get mass offset (in Da) subtracted from precursor m/z to obtain neutral mass.

    Default is exact ion-mass offsets (electron mass included on all adducts).
    Pass legacy=True to use the pre-revision neutral-atom offsets for reproducing
    original-submission numbers.
    """
    if not adduct:
        return 0.0
    table = _LEGACY_SPECTRA_ADDUCT_MASS_CORRECTION if legacy else _CORRECTOR_ADDUCT_ION_MASS_OFFSETS
    if legacy or _LEGACY_MODE:
        table = _LEGACY_SPECTRA_ADDUCT_MASS_CORRECTION
    return table.get(adduct.strip(), 0.0)


# ---------------------------------------------------------------------------
# Pre-generated delta tables (cached) to avoid repeated meshgrid/itertools
# ---------------------------------------------------------------------------
_DELTA_CACHE = {}  # key: (device_str, tuple(deltas_per_elem)) -> Tensor(C, num_non_h)

# Tolerance for the H +/-1 fast-path: if the base formula's mass differs
# from the target mass by approximately one hydrogen atom (within this
# tolerance), the formula is corrected by simply adjusting H by +/-1,
# bypassing the full combinatorial search.
_H_FASTPATH_TOL = 0.3  # Da


def _get_delta_table(device: torch.device, deltas_per_elem: List[int]) -> torch.Tensor:
    """Cached integer delta combinations (per-element variable range)."""
    key = (str(device), tuple(deltas_per_elem))
    if key not in _DELTA_CACHE:
        ranges = [list(range(-d, d + 1)) for d in deltas_per_elem]
        combos = list(itertools.product(*ranges))
        _DELTA_CACHE[key] = torch.tensor(combos, dtype=torch.long, device=device)
    return _DELTA_CACHE[key]


def _compute_dbe(counts: torch.Tensor, element_names: List[str]) -> torch.Tensor:
    """Double-bond equivalents (DBE) for a batch of count vectors.

    DBE = C − (H + F + Cl + Br + I)/2 + (N + P)/2 + 1.
    ``counts`` shape: (..., K) or (K,).  Returns float tensor.
    """
    idx = {e: i for i, e in enumerate(element_names)}
    C = counts[..., idx.get('C', -1)].float() if 'C' in idx else 0.0
    H = counts[..., idx.get('H', -1)].float() if 'H' in idx else 0.0
    N = counts[..., idx.get('N', -1)].float() if 'N' in idx else 0.0
    P = counts[..., idx.get('P', -1)].float() if 'P' in idx else 0.0
    X = sum(counts[..., idx.get(e, -1)].float() for e in ('F', 'Cl', 'Br', 'I') if e in idx)
    return C - (H + X) / 2 + (N + P) / 2 + 1.0


# ---------------------------------------------------------------------------
# Mass-corrected formula correction
# ---------------------------------------------------------------------------

def mass_correct_formula(
    pred_counts: torch.Tensor,
    target_mass: torch.Tensor,
    atom_masses: torch.Tensor,
    element_names: List[str],
    max_delta: Union[int, List[int]] = 1,
    mass_tol: float = 20.0,
    max_h_adjust: int = 10,
    max_total_change: int = None,
    h_element: str = "H",
    tie_break: str = "l1",
) -> torch.Tensor:
    """
    Correct predicted element counts to match a target mass.

    Strategy:
      1. Round predictions to nearest integer as ``base``.
      2. If base already matches target_mass within ``mass_tol``, return it.
      3. **H ±1 fast-path**: if the base mass differs from the target by
         approximately ±1 hydrogen atom (within ``_H_FASTPATH_TOL``),
         directly adjust H by ±1 and return — no combinatorial search.
      4. Enumerate all ±``max_delta`` adjustments for non-H elements.
         ``max_delta`` can be a scalar (same for all) or a list with one
         entry per element (H entry is ignored).
      5. If ``max_total_change`` is set, discard combinations whose
         ``sum(|delta_i|)`` exceeds the budget (H delta does NOT count).
      6. For each combination, compute required H count from residual mass.
      7. Pick the combination that satisfies:
         - H >= 0
         - |H - base_H| <= max_h_adjust
         - total_mass within mass_tol of target_mass
         - smallest mass error among valid candidates
      8. If no candidate satisfies constraints, fall back to the one with
         smallest mass error (closest match regardless of constraints).

    Args:
        pred_counts: Float tensor of shape ``(B, num_elements)`` or
            ``(num_elements,)``.
        target_mass: Float tensor of shape ``(B,)`` or scalar. Must match
            batch dimension of ``pred_counts``.
        atom_masses: Float tensor of shape ``(num_elements,)``.
        element_names: List of element symbols (e.g. ``['C','H','O',...]``).
        max_delta: Max adjustment for non-H elements. Scalar (default 1)
            applies uniformly; list/vector with ``len == num_elements``
            allows per-element limits. The H entry is ignored.
        mass_tol: Mass matching tolerance in ppm (default 20.0).
        max_h_adjust: Max allowed adjustment for H element (default 10).
        max_total_change: Max total atom count change (sum of absolute
            deltas across non-H elements, default None = unlimited).
        h_element: Symbol used for hydrogen (default ``'H'``).

    Returns:
        Long tensor of corrected counts, same shape as ``pred_counts``.
    """
    # ------------------------------------------------------------------
    # Handle shapes
    # ------------------------------------------------------------------
    single = pred_counts.ndim == 1
    if single:
        pred_counts = pred_counts.unsqueeze(0)
        target_mass = (
            target_mass.reshape(1)
            if isinstance(target_mass, torch.Tensor)
            else torch.tensor([target_mass], dtype=pred_counts.dtype, device=pred_counts.device)
        )

    device = pred_counts.device
    B, K = pred_counts.shape
    target_mass = target_mass.to(device)
    if target_mass.dim() == 0:
        target_mass = target_mass.unsqueeze(0).expand(B)

    # ------------------------------------------------------------------
    # 0. Convert ppm tolerance to absolute Da (per sample)
    # ------------------------------------------------------------------
    mass_tol_ppm = (
        mass_tol if isinstance(mass_tol, torch.Tensor)
        else torch.tensor(mass_tol, dtype=pred_counts.dtype, device=device)
    )
    if mass_tol_ppm.dim() == 0:
        mass_tol_ppm = mass_tol_ppm.unsqueeze(0)
    # ppm is relative to target mass; guard against zero target
    mass_tol_da = target_mass.abs() * mass_tol_ppm / 1e6       # (B,) or (1,)
    if mass_tol_da.shape[0] == 1:
        mass_tol_da = mass_tol_da.expand(B)

    # ------------------------------------------------------------------
    # 1. Base rounding & early exit
    # ------------------------------------------------------------------
    base = torch.round(pred_counts).clamp(min=0).long()          # (B, K)
    base_mass = (base.float() * atom_masses).sum(dim=1)           # (B,)
    base_err = (base_mass - target_mass).abs()                    # (B,)

    already_good = base_err < mass_tol_da                        # (B,)
    if already_good.all():
        return base.squeeze(0) if single else base

    # ------------------------------------------------------------------
    # 2. Prepare indices & per-element delta limits
    # ------------------------------------------------------------------
    try:
        h_idx = element_names.index(h_element)
    except ValueError:
        h_idx = -1

    # ------------------------------------------------------------------
    # 2b. H +/-1 fast-path: if base mass differs from target by ~1 H,
    #     directly adjust H and skip the full combinatorial search.
    # ------------------------------------------------------------------
    if h_idx >= 0:
        h_mass = atom_masses[h_idx]
        mass_diff = target_mass - base_mass  # (B,) positive = target heavier
        h_fastpath_tol = torch.tensor(
            _H_FASTPATH_TOL, device=device, dtype=pred_counts.dtype)

        fast_h_plus = ((mass_diff - h_mass).abs() < h_fastpath_tol) & (
            base[:, h_idx] + 1 >= 0)
        fast_h_minus = ((mass_diff + h_mass).abs() < h_fastpath_tol) & (
            base[:, h_idx] - 1 >= 0)
        fast_h_mask = fast_h_plus | fast_h_minus

        if fast_h_mask.any():
            fast_result = base.clone()
            fast_result[fast_h_plus, h_idx] += 1
            fast_result[fast_h_minus, h_idx] -= 1

            fast_mass = (fast_result.float() * atom_masses).sum(dim=1)
            fast_ok = (fast_mass - target_mass).abs() < mass_tol_da
            fast_h_mask = fast_h_mask & fast_ok

            already_good = already_good | fast_h_mask
            base[fast_h_mask, h_idx] = fast_result[fast_h_mask, h_idx]

            if already_good.all():
                return base.squeeze(0) if single else base

    if h_idx >= 0:
        non_h_indices = [i for i in range(K) if i != h_idx]
    else:
        non_h_indices = list(range(K))
    num_non_h = len(non_h_indices)

    # Resolve per-element max_delta
    if isinstance(max_delta, int):
        deltas_per_elem = [max_delta] * num_non_h
    else:
        if len(max_delta) != K:
            raise ValueError(
                f"max_delta list length ({len(max_delta)}) must match "
                f"num_elements ({K})."
            )
        deltas_per_elem = [max_delta[i] for i in non_h_indices]

    # Search space size
    C = 1
    for d in deltas_per_elem:
        C *= (2 * d + 1)
    if C > 1_000_000:
        raise RuntimeError(
            f"Search space too large: product of (2*delta_i+1) = {C}. "
            "Reduce max_delta or num_non_h."
        )

    # ------------------------------------------------------------------
    # 3. Generate all delta combinations (cached) + total-change filter
    # ------------------------------------------------------------------
    delta_table = _get_delta_table(device, deltas_per_elem)  # (C, num_non_h)
    if max_total_change is not None:
        total_changes = delta_table.abs().sum(dim=1)          # (C,)
        delta_table = delta_table[total_changes <= max_total_change]
    C = delta_table.shape[0]

    # ------------------------------------------------------------------
    # 4. Vectorized evaluation of all combinations
    #    Shape: (B, C, num_non_h)
    # ------------------------------------------------------------------
    base_non_h = base[:, non_h_indices]                           # (B, num_non_h)
    cand_non_h = base_non_h.unsqueeze(1) + delta_table.unsqueeze(0)  # (B, C, num_non_h)
    cand_non_h = cand_non_h.clamp(min=0)

    # Non-H mass per candidate
    m_non_h = atom_masses[non_h_indices]                          # (num_non_h,)
    mass_non_h = (cand_non_h.float() * m_non_h).sum(dim=2)        # (B, C)

    # ------------------------------------------------------------------
    # 5. Hydrogen as complement
    # ------------------------------------------------------------------
    if h_idx >= 0:
        h_mass = atom_masses[h_idx]
        residual = target_mass.unsqueeze(1) - mass_non_h           # (B, C)
        h_needed = torch.round(residual / h_mass).long()           # (B, C)

        # Constraints
        valid_h = (h_needed >= 0) & (
            (h_needed - base[:, h_idx].unsqueeze(1)).abs() <= max_h_adjust
        )                                                           # (B, C)

        total_mass = mass_non_h + h_needed.float() * h_mass         # (B, C)
    else:
        # No H element — total mass is just non-H mass
        valid_h = torch.ones((B, C), dtype=torch.bool, device=device)
        total_mass = mass_non_h
        h_needed = None

    mass_error = (total_mass - target_mass.unsqueeze(1)).abs()     # (B, C)
    valid_mass = mass_error < mass_tol_da.unsqueeze(1)             # (B, C)
    valid = valid_h & valid_mass                                   # (B, C)

    # ------------------------------------------------------------------
    # 6. Select best candidate per sample
    #    Primary: smallest mass error.
    #    Secondary (tie-breaker): closest to raw prediction (L1 distance).
    #    This prevents the corrector from introducing unreasonable element
    #    changes just to barely improve mass error.
    # ------------------------------------------------------------------
    result = base.clone()                                           # (B, K)
    MASS_ERR_EPS = 1e-3  # Da tolerance for considering candidates tied

    for b in range(B):
        if already_good[b]:
            continue

        valid_b = valid[b]
        if valid_b.any():
            valid_indices = torch.where(valid_b)[0]
            valid_mass_errs = mass_error[b, valid_indices]
            best_mass_err = valid_mass_errs.min()

            # Candidates whose mass error is within epsilon of the best
            near_best = valid_mass_errs <= best_mass_err + MASS_ERR_EPS
            candidates = valid_indices[near_best]

            if candidates.numel() > 1:
                # Build full candidate formulas (including H) for distance calc
                cand_full = torch.zeros(candidates.numel(), K, device=device, dtype=torch.long)
                cand_full[:, non_h_indices] = cand_non_h[b, candidates]
                if h_idx >= 0 and h_needed is not None:
                    cand_full[:, h_idx] = h_needed[b, candidates]

                if tie_break == "dbe" and element_names is not None:
                    # Primary: closest DBE to raw prediction
                    dbe_cand = _compute_dbe(cand_full, element_names)
                    dbe_raw = _compute_dbe(base[b:b + 1], element_names)
                    dbe_dist = (dbe_cand - dbe_raw).abs()
                    best_dbe = dbe_dist.min()
                    near_dbe = dbe_dist <= best_dbe + 1e-4
                    dbe_candidates = torch.where(near_dbe)[0]
                    if dbe_candidates.numel() == 1:
                        best_idx = candidates[dbe_candidates[0]]
                    else:
                        # Fallback: L1 among DBE-tied candidates
                        cand_dbe = cand_full[dbe_candidates]
                        pred_dist = (cand_dbe.float() - pred_counts[b]).abs().sum(dim=1)
                        best_idx = candidates[dbe_candidates[pred_dist.argmin()]]
                else:
                    # L1 distance to raw prediction (default)
                    pred_dist = (cand_full.float() - pred_counts[b]).abs().sum(dim=1)
                    best_idx = candidates[pred_dist.argmin()]
            else:
                best_idx = candidates[0]
        elif _LEGACY_MODE:
            best_idx = mass_error[b].argmin()
        else:
            # Fallback: smallest mass error among non-negative-H candidates
            if h_needed is not None and (h_needed[b] >= 0).any():
                nn_pool = torch.where(h_needed[b] >= 0)[0]
                best_idx = nn_pool[mass_error[b, nn_pool].argmin()]
            else:
                best_idx = mass_error[b].argmin()

        result[b, non_h_indices] = cand_non_h[b, best_idx]
        if h_idx >= 0 and h_needed is not None:
            result[b, h_idx] = h_needed[b, best_idx] if _LEGACY_MODE else torch.clamp(h_needed[b, best_idx], min=0)

    return result.squeeze(0) if single else result


# ---------------------------------------------------------------------------
# Greedy / priority-based fast variant (optional, even faster)
# ---------------------------------------------------------------------------

def mass_correct_formula_greedy(
    pred_counts: torch.Tensor,
    target_mass: torch.Tensor,
    atom_masses: torch.Tensor,
    element_names: List[str],
    mass_tol: float = 20.0,
    max_h_adjust: int = 10,
    max_total_change: int = None,
    h_element: str = "H",
    max_search_depth: int = 5,
) -> torch.Tensor:
    """
    Fast greedy variant that does NOT enumerate all combinations.

    Strategy:
      1. Round to ``base``.
      2. Compute residual mass Δm.
      3. Rank non-H elements by how much a ±1 adjustment improves mass error.
      4. Only expand the top-``max_search_depth`` elements (each ±1).
      5. If ``max_total_change`` is set, discard combinations whose
         ``sum(|delta_i|)`` exceeds the budget.
      6. H is still solved analytically from residual mass.

    Search space: up to 3^max_search_depth (e.g. 243 for depth=5),
    further reduced by ``max_total_change``.
    Much faster than full enumeration when K is large, but may miss
    non-top-5 element adjustments.

    Args: same as ``mass_correct_formula`` except the search is limited
        to ±1 on the top-``max_search_depth`` elements regardless of
        ``max_delta``.
    """
    single = pred_counts.ndim == 1
    if single:
        pred_counts = pred_counts.unsqueeze(0)
        target_mass = (
            target_mass.reshape(1)
            if isinstance(target_mass, torch.Tensor)
            else torch.tensor([target_mass], dtype=pred_counts.dtype, device=pred_counts.device)
        )

    device = pred_counts.device
    B, K = pred_counts.shape
    target_mass = target_mass.to(device)
    if target_mass.dim() == 0:
        target_mass = target_mass.unsqueeze(0).expand(B)

    # ppm -> Da per sample
    mass_tol_ppm = (
        mass_tol if isinstance(mass_tol, torch.Tensor)
        else torch.tensor(mass_tol, dtype=pred_counts.dtype, device=device)
    )
    if mass_tol_ppm.dim() == 0:
        mass_tol_ppm = mass_tol_ppm.unsqueeze(0)
    mass_tol_da = target_mass.abs() * mass_tol_ppm / 1e6           # (B,) or (1,)
    if mass_tol_da.shape[0] == 1:
        mass_tol_da = mass_tol_da.expand(B)

    base = torch.round(pred_counts).clamp(min=0).long()
    base_mass = (base.float() * atom_masses).sum(dim=1)
    base_err = (base_mass - target_mass).abs()

    already_good = base_err < mass_tol_da
    if already_good.all():
        return base.squeeze(0) if single else base

    try:
        h_idx = element_names.index(h_element)
    except ValueError:
        h_idx = -1

    # ------------------------------------------------------------------
    # H +/-1 fast-path (same as in mass_correct_formula)
    # ------------------------------------------------------------------
    if h_idx >= 0:
        h_mass = atom_masses[h_idx]
        mass_diff = target_mass - base_mass
        h_fastpath_tol = torch.tensor(
            _H_FASTPATH_TOL, device=device, dtype=pred_counts.dtype)

        fast_h_plus = ((mass_diff - h_mass).abs() < h_fastpath_tol) & (
            base[:, h_idx] + 1 >= 0)
        fast_h_minus = ((mass_diff + h_mass).abs() < h_fastpath_tol) & (
            base[:, h_idx] - 1 >= 0)
        fast_h_mask = fast_h_plus | fast_h_minus

        if fast_h_mask.any():
            fast_result = base.clone()
            fast_result[fast_h_plus, h_idx] += 1
            fast_result[fast_h_minus, h_idx] -= 1

            fast_mass = (fast_result.float() * atom_masses).sum(dim=1)
            fast_ok = (fast_mass - target_mass).abs() < mass_tol_da
            fast_h_mask = fast_h_mask & fast_ok

            already_good = already_good | fast_h_mask
            base[fast_h_mask, h_idx] = fast_result[fast_h_mask, h_idx]

            if already_good.all():
                return base.squeeze(0) if single else base

    if h_idx >= 0:
        non_h_indices = [i for i in range(K) if i != h_idx]
    else:
        non_h_indices = list(range(K))
    num_non_h = len(non_h_indices)

    result = base.clone()

    for b in range(B):
        if already_good[b]:
            continue

        # Rank non-H elements by mass-improvement potential
        base_b = base[b]
        residual = target_mass[b].item() - base_mass[b].item()

        improvements = []
        for idx_pos, elem_idx in enumerate(non_h_indices):
            m = atom_masses[elem_idx].item()
            # How much does +1 or -1 improve |residual|?
            # +1 changes mass by +m
            # -1 changes mass by -m (if base > 0)
            imp_plus = abs(residual) - abs(residual - m)
            imp_minus = (
                abs(residual) - abs(residual + m)
                if base_b[elem_idx].item() > 0
                else -1e9
            )
            best_imp = max(imp_plus, imp_minus)
            improvements.append((best_imp, idx_pos, elem_idx))

        # Sort descending by improvement; take top depth
        improvements.sort(reverse=True)
        top_depth = min(max_search_depth, num_non_h)
        top_positions = [improvements[i][1] for i in range(top_depth)]

        # Build small delta table for top elements only
        if top_depth > 0:
            deltas = torch.tensor(
                list(itertools.product([-1, 0, 1], repeat=top_depth)),
                dtype=torch.long, device=device,
            )  # (3^depth, top_depth)
            if max_total_change is not None:
                total_changes = deltas.abs().sum(dim=1)
                deltas = deltas[total_changes <= max_total_change]
            C = deltas.shape[0]

            # Apply deltas to top elements
            base_top = base_b[[non_h_indices[p] for p in top_positions]].unsqueeze(0)  # (1, depth)
            cand_top = base_top + deltas                                                    # (C, depth)
            cand_top = cand_top.clamp(min=0)

            # Full candidate: start from base, override top positions
            # mass of non-H elements
            full_cand = base_b[non_h_indices].unsqueeze(0).expand(C, -1).clone()            # (C, num_non_h)
            for j, pos in enumerate(top_positions):
                full_cand[:, pos] = cand_top[:, j]

            m_non_h = atom_masses[non_h_indices]                                            # (num_non_h,)
            mass_non_h = (full_cand.float() * m_non_h).sum(dim=1)                           # (C,)

            if h_idx >= 0:
                h_mass = atom_masses[h_idx].item()
                res = target_mass[b].item() - mass_non_h                                    # (C,)
                h_needed = torch.round(res / h_mass).long()                                 # (C,)
                valid_h = (h_needed >= 0) & ((h_needed - base_b[h_idx]).abs() <= max_h_adjust)
                total_mass = mass_non_h + h_needed.float() * h_mass
            else:
                valid_h = torch.ones(C, dtype=torch.bool, device=device)
                total_mass = mass_non_h
                h_needed = None

            mass_error = (total_mass - target_mass[b]).abs()                                # (C,)
            mass_tol_b = mass_tol_da[b].item()
            valid = valid_h & (mass_error < mass_tol_b)                                     # (C,)

            MASS_ERR_EPS = 1e-3
            if valid.any():
                valid_indices = torch.where(valid)[0]
                valid_mass_errs = mass_error[valid_indices]
                best_mass_err = valid_mass_errs.min()
                near_best = valid_mass_errs <= best_mass_err + MASS_ERR_EPS
                candidates = valid_indices[near_best]

                if candidates.numel() > 1:
                    cand_full = torch.zeros(candidates.numel(), K, device=device, dtype=torch.long)
                    cand_full[:, non_h_indices] = full_cand[candidates]
                    if h_idx >= 0 and h_needed is not None:
                        cand_full[:, h_idx] = h_needed[candidates]
                    pred_dist = (cand_full.float() - pred_counts[b]).abs().sum(dim=1)
                    best_idx = candidates[pred_dist.argmin()]
                else:
                    best_idx = candidates[0]
            else:
                if h_needed is not None and (h_needed >= 0).any():
                    nn_pool = torch.where(h_needed >= 0)[0]
                    best_idx = nn_pool[mass_error[nn_pool].argmin()]
                else:
                    best_idx = mass_error.argmin()

            # Write back
            for j, pos in enumerate(top_positions):
                result[b, non_h_indices[pos]] = full_cand[best_idx, pos]
            if h_idx >= 0 and h_needed is not None:
                result[b, h_idx] = torch.clamp(h_needed[best_idx], min=0)
        else:
            # No non-H elements to adjust; only try H
            if h_idx >= 0:
                h_mass = atom_masses[h_idx].item()
                res = target_mass[b].item() - base_mass[b].item()
                h_needed = int(round(res / h_mass))
                if h_needed >= 0 and abs(h_needed - base_b[h_idx].item()) <= max_h_adjust:
                    result[b, h_idx] = h_needed

    return result.squeeze(0) if single else result


# ---------------------------------------------------------------------------
# Top-k variant: best candidate + ranked alternatives
# ---------------------------------------------------------------------------

def mass_correct_formula_topk(
    pred_counts: torch.Tensor,
    target_mass: torch.Tensor,
    atom_masses: torch.Tensor,
    element_names: List[str],
    max_delta: Union[int, List[int]] = 1,
    mass_tol: float = 20.0,
    max_h_adjust: int = 10,
    max_total_change: int = None,
    h_element: str = "H",
    tie_break: str = "l1",
    topk: int = 5,
) -> List[List[tuple]]:
    """Top-k mass-corrected formula candidates per sample.

    Rank 1 is guaranteed identical to ``mass_correct_formula`` with the same
    arguments (it is computed by calling that function), including the H±1
    fast-path and the unconstrained fallback behavior.  Ranks 2..k are the
    remaining *distinct* candidate formulas that satisfy all constraints
    (mass tolerance, H-adjust limit, total-change budget), sorted by
    (mass error, L1 distance to the raw prediction).  When no candidate
    satisfies the constraints, ranks 2..k fall back to the closest-mass
    combinations, mirroring the fallback in ``mass_correct_formula``.

    Only the ``"full"`` enumeration strategy is supported (the greedy variant
    does not define a meaningful candidate set).

    Args:
        Same as ``mass_correct_formula``, plus ``topk``.

    Returns:
        List of length B; each entry is a list of up to ``topk`` tuples
        ``(counts, mass_error_da)`` where ``counts`` is a long tensor of
        shape ``(num_elements,)`` and ``mass_error_da`` is the absolute
        mass error in Dalton.
    """
    single = pred_counts.ndim == 1
    if single:
        pred_counts = pred_counts.unsqueeze(0)
    target_mass = torch.as_tensor(
        target_mass, dtype=pred_counts.dtype, device=pred_counts.device
    ).reshape(-1)

    device = pred_counts.device
    B, K = pred_counts.shape
    if target_mass.numel() == 1 and B > 1:
        target_mass = target_mass.expand(B)
    if target_mass.shape[0] != B:
        raise ValueError(
            f"target_mass has {target_mass.shape[0]} entries but pred_counts "
            f"has batch size {B}.")

    # Rank-1 via the reference single-best implementation (exact pipeline behavior)
    top1 = mass_correct_formula(
        pred_counts, target_mass, atom_masses, element_names,
        max_delta=max_delta, mass_tol=mass_tol,
        max_h_adjust=max_h_adjust, max_total_change=max_total_change,
        h_element=h_element, tie_break=tie_break,
    )  # (B, K) long

    # ppm -> Da tolerance per sample
    mass_tol_da = target_mass.abs() * float(mass_tol) / 1e6  # (B,)

    base = torch.round(pred_counts).clamp(min=0).long()      # (B, K)
    try:
        h_idx = element_names.index(h_element)
    except ValueError:
        h_idx = -1
    non_h_indices = [i for i in range(K) if i != h_idx] if h_idx >= 0 else list(range(K))

    # Resolve per-element delta limits (H entry ignored, same as reference)
    if isinstance(max_delta, int):
        deltas_per_elem = [max_delta] * len(non_h_indices)
    else:
        if len(max_delta) != K:
            raise ValueError(
                f"max_delta list length ({len(max_delta)}) must match "
                f"num_elements ({K})."
            )
        deltas_per_elem = [max_delta[i] for i in non_h_indices]

    delta_table = _get_delta_table(device, deltas_per_elem)  # (C, num_non_h)
    if max_total_change is not None:
        delta_table = delta_table[delta_table.abs().sum(dim=1) <= max_total_change]
    C = delta_table.shape[0]

    # Vectorized candidate evaluation (same formulas as mass_correct_formula)
    base_non_h = base[:, non_h_indices]                                # (B, num_non_h)
    cand_non_h = (base_non_h.unsqueeze(1) + delta_table.unsqueeze(0)).clamp(min=0)
    m_non_h = atom_masses[non_h_indices]
    mass_non_h = (cand_non_h.float() * m_non_h).sum(dim=2)             # (B, C)
    if h_idx >= 0:
        h_mass = atom_masses[h_idx]
        h_needed = torch.round((target_mass.unsqueeze(1) - mass_non_h) / h_mass).long()
        valid_h = (h_needed >= 0) & (
            (h_needed - base[:, h_idx].unsqueeze(1)).abs() <= max_h_adjust
        )
        total_mass = mass_non_h + h_needed.float() * h_mass
    else:
        h_needed = None
        valid_h = torch.ones((B, C), dtype=torch.bool, device=device)
        total_mass = mass_non_h
    mass_error = (total_mass - target_mass.unsqueeze(1)).abs()         # (B, C)
    valid = valid_h & (mass_error < mass_tol_da.unsqueeze(1))          # (B, C)

    results = []
    for b in range(B):
        t1 = top1[b]
        t1_err = float(((t1.float() * atom_masses).sum() - target_mass[b]).abs())
        entries = [(t1, t1_err)]

        # Build full candidate vectors for this sample
        full_b = torch.zeros(C, K, dtype=torch.long, device=device)
        full_b[:, non_h_indices] = cand_non_h[b]
        if h_idx >= 0 and h_needed is not None:
            full_b[:, h_idx] = torch.clamp(h_needed[b], min=0)

        pool = torch.where(valid[b])[0]
        if pool.numel() == 0:
            if h_needed is not None and (h_needed[b] >= 0).any():
                pool = torch.where(h_needed[b] >= 0)[0]
            else:
                pool = torch.arange(C, device=device)

        pool_vecs = full_b[pool]                                       # (P, K)
        pool_err = mass_error[b][pool]                                 # (P,)
        pool_l1 = (pool_vecs.float() - pred_counts[b].unsqueeze(0)).abs().sum(dim=1)

        # Deduplicate identical count vectors (clamping at 0 can merge deltas),
        # keeping the best (mass_err, l1) per unique vector.
        uniq_vecs, inverse = torch.unique(pool_vecs, dim=0, return_inverse=True)
        best_err = torch.full((uniq_vecs.shape[0],), float('inf'))
        best_l1 = torch.full((uniq_vecs.shape[0],), float('inf'))
        for u in range(uniq_vecs.shape[0]):
            sel = inverse == u
            e = pool_err[sel]
            l1 = pool_l1[sel]
            j = int(torch.argmin(e).item())
            best_err[u] = e[j]
            best_l1[u] = l1[j]

        # Sort by (mass error, L1 distance) via numpy lexsort (last key primary)
        order = np.lexsort((best_l1.numpy(), best_err.numpy()))
        t1_key = tuple(t1.tolist())
        for u in order:
            if len(entries) >= topk:
                break
            vec = uniq_vecs[int(u)]
            if tuple(vec.tolist()) == t1_key:
                continue  # rank-1 already emitted
            entries.append((vec, float(best_err[int(u)].item())))
        results.append(entries)

    if single:
        return results  # still a list of one sample's candidate list
    return results


# ---------------------------------------------------------------------------
# Convenience wrapper: choose strategy based on search space size
# ---------------------------------------------------------------------------

def correct_formula(
    pred_counts: torch.Tensor,
    target_mass: torch.Tensor,
    atom_masses: torch.Tensor,
    element_names: List[str],
    strategy: str = "auto",
    max_delta: Union[int, List[int]] = 1,
    mass_tol: float = 20.0,
    max_h_adjust: int = 10,
    max_total_change: int = None,
    h_element: str = "H",
    max_search_depth: int = 5,
    tie_break: str = "l1",
) -> torch.Tensor:
    """
    Unified formula correction entry point.

    ``mass_tol`` is expressed in ppm (parts per million) relative to
    ``target_mass`` and is converted internally to an absolute Da threshold.

    ``strategy`` options:
      - ``"auto"`` : use full search if product of (2*max_delta_i+1) <= 50k,
        else fallback to greedy.
      - ``"full"`` : exhaustive combinatorial search (``mass_correct_formula``).
      - ``"greedy"`` : priority-based greedy search
        (``mass_correct_formula_greedy``).
    """
    K = len(element_names)
    has_h = h_element in element_names
    if isinstance(max_delta, int):
        search_space = (2 * max_delta + 1) ** (K - 1 if has_h else K)
    else:
        deltas = [max_delta[i] for i in range(K) if element_names[i] != h_element]
        search_space = 1
        for d in deltas:
            search_space *= (2 * d + 1)

    if strategy == "auto":
        strategy = "full" if search_space <= 50_000 else "greedy"

    if strategy == "full":
        return mass_correct_formula(
            pred_counts, target_mass, atom_masses, element_names,
            max_delta=max_delta, mass_tol=mass_tol,
            max_h_adjust=max_h_adjust, max_total_change=max_total_change,
            h_element=h_element,
            tie_break=tie_break,
        )
    else:
        return mass_correct_formula_greedy(
            pred_counts, target_mass, atom_masses, element_names,
            mass_tol=mass_tol, max_h_adjust=max_h_adjust,
            max_total_change=max_total_change,
            h_element=h_element, max_search_depth=max_search_depth,
        )


from contextlib import contextmanager

@contextmanager
def corrector_mode(legacy: bool = False):
    """Temporarily switch corrector offsets and fallback rule (legacy=True reproduces pre-revision outputs)."""
    global _LEGACY_MODE
    prev = _LEGACY_MODE
    _LEGACY_MODE = legacy
    try:
        yield
    finally:
        _LEGACY_MODE = prev
