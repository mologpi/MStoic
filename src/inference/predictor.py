"""High-level inference interface for MStoic formula prediction.

Wraps the full prediction pipeline — peak preprocessing (identical to the
evaluation path of ``SpectrumDataset.__getitem__``), model forward pass, and
optional mass-constrained formula correction — behind a single class, so a
user can predict the molecular formula of one MS/MS spectrum without building
a SQLite database first.

Typical usage::

    from src.inference import MStoicPredictor

    predictor = MStoicPredictor()          # bundled published checkpoint + config
    result = predictor.predict(
        mz=[73.04, 147.06, 180.06],
        intensity=[40.0, 100.0, 12.0],
        precursor_mz=180.0634,
        adduct='[M+H]+',                   # None / 'Unknown' also supported
        collision_energy=20.0,             # None -> model's unknown-CE embedding
        mode='corrected',                  # 'direct' | 'corrected' | 'both'
        topk=5,
    )
    for cand in result.candidates:
        print(cand.rank, cand.formula, f'{cand.mass_error_ppm:.2f} ppm')
"""

import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from ..data.adduct_normalizer import ADDUCT_SYNONYMS
from ..evaluation.formula_correction import (
    correct_formula,
    mass_correct_formula_topk,
    spectra_adduct_mass_correction,
)
from ..models.checkpoint_utils import build_ms_encoder_from_checkpoint

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = _REPO_ROOT / 'checkpoints' / 'mstoic_full+_e200.pt'
DEFAULT_CONFIG = _REPO_ROOT / 'docs' / 'example_dataset_config.json'

# Correction defaults — identical to MetricsCollector defaults used to produce
# the paper's evaluation numbers (scripts/evaluation/evaluate_model.py).
DEFAULT_MASS_TOL_PPM = 20.0
DEFAULT_MAX_H_ADJUST = 10
DEFAULT_MAX_TOTAL_CHANGE = 4
DEFAULT_STRATEGY = 'full'
DEFAULT_TIE_BREAK = 'l1'

# Precursor peak matching tolerance — identical to SpectrumDataset.
_PRECURSOR_MZ_TOL = 0.02  # Da

# Internal batch chunk size for predict_batch (memory guard).
_BATCH_CHUNK = 64


def default_max_delta(element_names: List[str]) -> List[int]:
    """Per-element search radius matching MetricsCollector defaults:
    C/O/N → 2, H → 0 (H is solved analytically), all others → 1."""
    return [2 if e in ('C', 'O', 'N') else (0 if e == 'H' else 1)
            for e in element_names]


def counts_to_hill_formula(counts: Dict[str, int]) -> str:
    """Format an element-count dict as a Hill-ordered formula string."""
    parts = []
    for key in ('C', 'H'):
        c = int(counts.get(key, 0))
        if c > 0:
            parts.append(f'{key}{c if c > 1 else ""}')
    for key in sorted(k for k in counts if k not in ('C', 'H')):
        c = int(counts[key])
        if c > 0:
            parts.append(f'{key}{c if c > 1 else ""}')
    return ''.join(parts)


@dataclass
class FormulaCandidate:
    """One predicted molecular formula candidate."""
    rank: int
    formula: str                      # Hill-ordered formula string
    counts: Dict[str, int]            # element -> count (non-zero only)
    mass: float                       # neutral monoisotopic mass of the formula
    mass_error_ppm: Optional[float]   # vs. correction target; None if unknown
    corrected: bool                   # False for the direct (raw) prediction
    within_tolerance: Optional[bool]  # mass within mass_tol of target

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PredictionResult:
    """Result of one spectrum prediction."""
    mode: str
    candidates: List[FormulaCandidate]
    direct_formula: str
    direct_counts: Dict[str, int]
    direct_raw_counts: Dict[str, float]  # unrounded model output (transparency)
    adduct: str                          # normalized adduct actually fed to the model
    adduct_known: bool
    predicted_adduct: str                # model's own adduct prediction (top-1)
    predicted_adduct_top3: List[Tuple[str, float]]
    precursor_mz: float
    neutral_mass: Optional[float]        # correction target actually used
    correction_note: str
    n_peaks_input: int
    n_peaks_used: int                    # after max_peaks truncation
    warnings: List[str] = field(default_factory=list)

    @property
    def best(self) -> FormulaCandidate:
        return self.candidates[0]

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


class MStoicPredictor:
    """Single-spectrum formula prediction interface for a trained MStoic encoder.

    Args:
        checkpoint: Path to a training checkpoint (.pt). Defaults to the
            bundled published model (mstoic_full+, final epoch 200).
        config: Path to the dataset config JSON matching the checkpoint.
            Defaults to the bundled example config.
        device: 'auto' | 'cpu' | 'cuda' | torch.device.
        max_peaks: Peak-table size. Defaults to the checkpoint's training
            value (published model: 100).
        mass_tol_ppm / max_delta / max_h_adjust / max_total_change /
        strategy / tie_break: correction defaults, overridable per call.
            Defaults reproduce the evaluation pipeline exactly.
    """

    def __init__(
        self,
        checkpoint: Union[str, Path] = None,
        config: Union[str, Path] = None,
        device: Union[str, torch.device] = 'auto',
        max_peaks: Optional[int] = None,
        mass_tol_ppm: float = DEFAULT_MASS_TOL_PPM,
        max_delta: Union[int, List[int], None] = None,
        max_h_adjust: int = DEFAULT_MAX_H_ADJUST,
        max_total_change: Optional[int] = DEFAULT_MAX_TOTAL_CHANGE,
        strategy: str = DEFAULT_STRATEGY,
        tie_break: str = DEFAULT_TIE_BREAK,
    ):
        checkpoint = Path(checkpoint) if checkpoint else DEFAULT_CHECKPOINT
        config = Path(config) if config else DEFAULT_CONFIG
        if not checkpoint.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint}. "
                "Download it from https://huggingface.co/mologpi/MStoic "
                "(e.g. `hf download mologpi/MStoic mstoic_full+_e200.pt "
                "--local-dir checkpoints/`) or pass checkpoint= explicitly.")
        if not config.exists():
            raise FileNotFoundError(f"Dataset config not found: {config}")

        if str(device) == 'auto':
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = torch.device(device)

        with open(config, 'r', encoding='utf-8') as f:
            self.config = json.load(f)
        self.config_path = config
        self.checkpoint_path = checkpoint

        self.element_names: List[str] = self.config['formulas']['atom_types']
        self.atom_masses = torch.tensor(
            self.config['formulas']['atom_masses'], dtype=torch.float32)
        self.adduct_list: List[str] = self.config['adducts']['from_spectra_table']
        self.adduct_to_index = {a: i for i, a in enumerate(self.adduct_list)}
        self.unknown_adduct_index = self.adduct_to_index.get('Unknown', 0)

        ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
        ckpt_args = ckpt.get('args', {})
        self.max_peaks = int(max_peaks or ckpt_args.get('max_peaks', 100))

        fp_dim = self.config.get('fingerprints', {}).get('dimension', 512)
        fp_output_type = self.config.get('fingerprints', {}).get('output_type', 'continuous')
        self.model = build_ms_encoder_from_checkpoint(
            ckpt, self.config, fp_dim=fp_dim,
            fp_output_type=fp_output_type, device=self.device)
        self.model.requires_grad_(False)
        self.model.eval()

        # Correction defaults
        self.mass_tol_ppm = float(mass_tol_ppm)
        self.max_delta = max_delta  # None -> resolved per element_names
        self.max_h_adjust = int(max_h_adjust)
        self.max_total_change = max_total_change
        self.strategy = strategy
        self.tie_break = tie_break

    # ------------------------------------------------------------------
    # Input normalization helpers
    # ------------------------------------------------------------------
    def _normalize_adduct(self, adduct, warnings: List[str]) -> Tuple[str, int]:
        """Map a user adduct string to (normalized_string, model index).

        Unknown / unrecognized forms map to the 'Unknown' bucket (index 0),
        which the model natively supports.
        """
        if adduct is None:
            return 'Unknown', self.unknown_adduct_index
        a = str(adduct).strip()
        if not a or a.lower() == 'unknown':
            return 'Unknown', self.unknown_adduct_index
        a = ADDUCT_SYNONYMS.get(a, a)
        if a in self.adduct_to_index:
            return a, self.adduct_to_index[a]
        warnings.append(
            f"Adduct {adduct!r} is not in the trained adduct list; "
            f"using 'Unknown' bucket instead. Trained adducts: "
            f"{[x for x in self.adduct_list if x != 'Unknown']}")
        return 'Unknown', self.unknown_adduct_index

    @staticmethod
    def _parse_ion_mode(ion_mode, adduct: str) -> int:
        """ion_mode index: 0 = negative, 1 = positive (matches SpectrumDataset)."""
        if ion_mode is None:
            # Infer from adduct sign; default positive (majority of training data)
            if adduct and adduct.rstrip().endswith('-'):
                return 0
            return 1
        s = str(ion_mode).strip().lower()
        if s in ('positive', 'pos', '+', '1'):
            return 1
        if s in ('negative', 'neg', '-', '0'):
            return 0
        raise ValueError(f"Cannot parse ion_mode {ion_mode!r}; "
                         "use 'positive'/'negative'.")

    def _preprocess_peaks(
        self,
        mz: Sequence[float],
        intensity: Sequence[float],
        precursor_mz: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Replicates SpectrumDataset.__getitem__ peak preprocessing (eval path).

        Steps: precursor selection (strongest peak within 0.02 Da; virtual
        precursor appended if absent) -> intensity-based truncation keeping
        the precursor -> sort by m/z -> precursor mask -> base-peak
        normalization -> zero padding to max_peaks.

        Returns:
            (mz_arr, intensity_arr, precursor_mask, n_peaks) — all float32
            arrays of shape (max_peaks,) except n_peaks (int).
        """
        peaks = [[float(m), float(i)] for m, i in zip(mz, intensity)]
        if len(peaks) == 0:
            raise ValueError('Empty peak list: at least one MS/MS peak is required.')
        for m, i in peaks:
            if not (math.isfinite(m) and math.isfinite(i)):
                raise ValueError(f'Non-finite peak value: mz={m}, intensity={i}')

        # 1. Precursor: strongest peak within tolerance; virtual peak if absent
        precursor_idx = None
        best_intensity = -1.0
        if precursor_mz > 0:
            for i, (m, it) in enumerate(peaks):
                if abs(m - precursor_mz) < _PRECURSOR_MZ_TOL and it > best_intensity:
                    best_intensity = it
                    precursor_idx = i
        if precursor_idx is None and precursor_mz > 0:
            peaks.append([float(precursor_mz), 0.0])
            precursor_idx = len(peaks) - 1

        # 2. Truncation: top (max_peaks-1) by intensity + precursor
        if len(peaks) > self.max_peaks:
            if precursor_idx is not None:
                others = [(i, p) for i, p in enumerate(peaks) if i != precursor_idx]
                others.sort(key=lambda x: x[1][1], reverse=True)
                keep = {i for i, _ in others[:self.max_peaks - 1]}
                keep.add(precursor_idx)
            else:
                order = sorted(range(len(peaks)), key=lambda i: peaks[i][1], reverse=True)
                keep = set(order[:self.max_peaks])
            peaks = [peaks[i] for i in range(len(peaks)) if i in keep]

        # 3. Sort by m/z ascending (stable — matches dataset behavior)
        peaks.sort(key=lambda p: p[0])
        n = len(peaks)

        mz_arr = np.zeros(self.max_peaks, dtype=np.float32)
        int_arr = np.zeros(self.max_peaks, dtype=np.float32)
        for i in range(n):
            mz_arr[i] = peaks[i][0]
            int_arr[i] = peaks[i][1]

        # 4. Precursor mask: strongest peak within tolerance (on sorted peaks)
        precursor_mask = np.zeros(self.max_peaks, dtype=np.float32)
        if precursor_mz > 0:
            best_i = None
            best_intensity = -1.0
            for i in range(n):
                if abs(float(mz_arr[i]) - precursor_mz) < _PRECURSOR_MZ_TOL \
                        and float(int_arr[i]) > best_intensity:
                    best_intensity = float(int_arr[i])
                    best_i = i
            if best_i is not None:
                precursor_mask[best_i] = 1.0

        # 5. Base-peak normalization (valid peaks only)
        if n > 0:
            max_intensity = int_arr[:n].max()
            if max_intensity > 0:
                int_arr[:n] /= max_intensity

        return mz_arr, int_arr, precursor_mask, n

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict(
        self,
        mz: Sequence[float],
        intensity: Sequence[float],
        precursor_mz: float,
        adduct: Optional[str] = None,
        collision_energy: Optional[float] = None,
        is_nce: bool = False,
        ion_mode: Union[str, int, None] = None,
        mode: str = 'corrected',
        topk: int = 5,
        neutral_mass: Optional[float] = None,
        use_predicted_adduct_for_correction: bool = False,
        **correction_overrides,
    ) -> PredictionResult:
        """Predict the molecular formula of a single MS/MS spectrum.

        Args:
            mz / intensity: peak lists (equal length, at least one peak).
            precursor_mz: observed precursor ion m/z (required, > 0).
            adduct: precursor adduct string, e.g. '[M+H]+'. None or 'Unknown'
                uses the model's unknown-adduct bucket (natively supported).
            collision_energy: collision energy as recorded (NCE value if
                is_nce=True). None -> the model's learnable unknown-CE path.
            is_nce: True if collision_energy is a normalized CE.
            ion_mode: 'positive'/'negative'; None infers from the adduct sign
                (default positive).
            mode: 'direct' (rounded raw prediction), 'corrected'
                (mass-constrained correction), or 'both'.
            topk: number of candidates to return. In 'direct' mode only one
                formula is defined, so a single candidate is returned; in
                'corrected' mode up to ``topk`` mass-degenerate alternatives
                are returned, rank 1 identical to the evaluation pipeline's
                corrected formula.
            neutral_mass: explicit correction target (neutral monoisotopic
                mass). Overrides the precursor_mz − adduct-mass derivation.
            use_predicted_adduct_for_correction: if the given adduct is
                unknown, use the model's own adduct prediction to derive the
                neutral mass for correction. Default False (matches the
                evaluation convention: neutral mass ≈ precursor m/z).
            correction_overrides: mass_tol_ppm, max_delta, max_h_adjust,
                max_total_change, strategy, tie_break.

        Returns:
            PredictionResult with ``candidates`` (top-k list),
            ``direct_formula`` and metadata.
        """
        spectrum = dict(
            mz=mz, intensity=intensity, precursor_mz=precursor_mz, adduct=adduct,
            collision_energy=collision_energy, is_nce=is_nce, ion_mode=ion_mode,
            neutral_mass=neutral_mass,
            use_predicted_adduct_for_correction=use_predicted_adduct_for_correction,
        )
        return self.predict_batch([spectrum], mode=mode, topk=topk,
                                  **correction_overrides)[0]

    def predict_batch(
        self,
        spectra: List[dict],
        mode: str = 'corrected',
        topk: int = 5,
        **correction_overrides,
    ) -> List[PredictionResult]:
        """Batch version of :meth:`predict`.

        Each entry of ``spectra`` is a dict with keys ``mz``, ``intensity``,
        ``precursor_mz`` and optional ``adduct``, ``collision_energy``,
        ``is_nce``, ``ion_mode``, ``neutral_mass``,
        ``use_predicted_adduct_for_correction``.
        """
        if mode not in ('direct', 'corrected', 'both'):
            raise ValueError(f"mode must be 'direct'|'corrected'|'both', got {mode!r}")
        if not spectra:
            return []

        # --- Resolve correction parameters (call > instance defaults) ---
        mass_tol_ppm = float(correction_overrides.get('mass_tol_ppm', self.mass_tol_ppm))
        max_delta = correction_overrides.get('max_delta', self.max_delta)
        if max_delta is None:
            max_delta = default_max_delta(self.element_names)
        max_h_adjust = int(correction_overrides.get('max_h_adjust', self.max_h_adjust))
        max_total_change = correction_overrides.get('max_total_change', self.max_total_change)
        strategy = correction_overrides.get('strategy', self.strategy)
        tie_break = correction_overrides.get('tie_break', self.tie_break)
        if topk > 1 and strategy != 'full':
            raise ValueError(
                f"topk>1 requires strategy='full' (got {strategy!r}); the greedy "
                "strategy does not define a candidate set. Use topk=1 or 'full'.")

        # --- Preprocess all spectra ---
        prep = []
        for spec in spectra:
            warnings: List[str] = []
            mz, intensity = spec['mz'], spec['intensity']
            if len(mz) != len(intensity):
                raise ValueError(
                    f"mz and intensity length mismatch: {len(mz)} vs {len(intensity)}")
            precursor_mz = float(spec.get('precursor_mz') or 0.0)
            if precursor_mz <= 0:
                raise ValueError(
                    'precursor_mz > 0 is required (model input and mass '
                    'correction both depend on the precursor ion).')
            adduct_str, adduct_idx = self._normalize_adduct(spec.get('adduct'), warnings)
            ce = spec.get('collision_energy')
            ce_val = float(ce) if ce is not None else -1.0  # -1 = unknown-CE sentinel
            is_nce = int(bool(spec.get('is_nce', False)))
            ion_mode_idx = self._parse_ion_mode(spec.get('ion_mode'), adduct_str)
            mz_arr, int_arr, pmask, n = self._preprocess_peaks(mz, intensity, precursor_mz)
            prep.append(dict(
                mz=mz_arr, intensity=int_arr, pmask=pmask, n=n,
                n_input=len(mz), ce=ce_val, is_nce=is_nce, ion_mode=ion_mode_idx,
                adduct_str=adduct_str, adduct_idx=adduct_idx,
                precursor_mz=precursor_mz, warnings=warnings,
                neutral_mass_override=spec.get('neutral_mass'),
                use_pred_adduct=bool(spec.get('use_predicted_adduct_for_correction', False)),
            ))

        # --- Model forward (chunked) ---
        # NOTE: every spectrum is padded to exactly ``self.max_peaks`` columns,
        # NOT to the chunk's max peak count. The released model's DeltaEmbedding
        # pools pairwise m/z differences without a padding mask, so zero-padding
        # columns act as a virtual m/z-0 peak. Padding count is irrelevant under
        # max pooling (one padding column == many), but ZERO padding columns
        # (batch-of-1 or the longest spectrum in a batch) changes the embedding.
        # Training and the paper's evaluation always ran on padded batches, so
        # padding to max_peaks reproduces the published numbers and makes
        # single-spectrum and batched prediction bit-identical.
        K = len(self.element_names)
        raw_counts = np.zeros((len(prep), K), dtype=np.float32)
        adduct_probs_all = np.zeros((len(prep), len(self.adduct_list)), dtype=np.float32)
        for start in range(0, len(prep), _BATCH_CHUNK):
            chunk = prep[start:start + _BATCH_CHUNK]
            B = len(chunk)
            max_n = self.max_peaks
            mz_t = torch.zeros(B, max_n)
            int_t = torch.zeros(B, max_n)
            pmask_t = torch.zeros(B, max_n)
            peak_mask_t = torch.zeros(B, max_n, dtype=torch.bool)
            ce_t = torch.zeros(B)
            nce_t = torch.zeros(B)
            ion_t = torch.zeros(B, dtype=torch.long)
            add_t = torch.zeros(B, dtype=torch.long)
            for i, p in enumerate(chunk):
                n = p['n']
                mz_t[i, :n] = torch.from_numpy(p['mz'][:n])
                int_t[i, :n] = torch.from_numpy(p['intensity'][:n])
                pmask_t[i, :n] = torch.from_numpy(p['pmask'][:n])
                peak_mask_t[i, :n] = True
                ce_t[i] = p['ce']
                nce_t[i] = p['is_nce']
                ion_t[i] = p['ion_mode']
                add_t[i] = p['adduct_idx']
            with torch.no_grad():
                out = self.model(
                    mz=mz_t.to(self.device), intensity=int_t.to(self.device),
                    collision_energy=ce_t.to(self.device), is_nce=nce_t.to(self.device),
                    ion_mode=ion_t.to(self.device), adduct=add_t.to(self.device),
                    precursor_mask=pmask_t.to(self.device),
                    mask=peak_mask_t.to(self.device), return_loss=False,
                )
            raw_counts[start:start + B] = out['precursor_atom_counts'].cpu().numpy()
            probs = torch.softmax(out['precursor_adduct_logits'].cpu(), dim=-1)
            adduct_probs_all[start:start + B] = probs.numpy()

        # --- Build results ---
        atom_masses_dev = self.atom_masses  # CPU tensors for correction
        results: List[PredictionResult] = []
        for i, p in enumerate(prep):
            warnings = list(p['warnings'])
            pred = torch.from_numpy(raw_counts[i])  # (K,) float

            # Direct (rounded) prediction
            direct = torch.round(pred).clamp(min=0).long()
            direct_counts = {e: int(c) for e, c in zip(self.element_names, direct.tolist()) if c > 0}
            direct_formula = counts_to_hill_formula(direct_counts)
            raw_dict = {e: float(v) for e, v in zip(self.element_names, pred.tolist())}

            # Adduct prediction (always reported; used for correction only if asked)
            probs = adduct_probs_all[i]
            top3_idx = np.argsort(-probs)[:3]
            adduct_top3 = [(self.adduct_list[j], float(probs[j])) for j in top3_idx]
            predicted_adduct = adduct_top3[0][0]

            # Correction target mass
            neutral_mass: Optional[float] = None
            correction_note = ''
            adduct_for_corr = p['adduct_str']
            if p['neutral_mass_override'] is not None:
                neutral_mass = float(p['neutral_mass_override'])
                correction_note = 'neutral_mass override'
            else:
                if (p['use_pred_adduct'] and p['adduct_idx'] == self.unknown_adduct_index
                        and predicted_adduct != 'Unknown'):
                    adduct_for_corr = predicted_adduct
                    correction_note = (
                        f"unknown adduct; neutral mass derived from the model's "
                        f"predicted adduct {predicted_adduct!r}")
                corr = spectra_adduct_mass_correction(adduct_for_corr)
                neutral_mass = p['precursor_mz'] - corr
                if p['adduct_idx'] == self.unknown_adduct_index and not p['use_pred_adduct']:
                    correction_note = (
                        'unknown adduct; assuming neutral mass ≈ precursor m/z '
                        '(pass neutral_mass= or use_predicted_adduct_for_correction=True '
                        'to override)')
                    warnings.append(correction_note)
                elif not correction_note:
                    correction_note = f'precursor_mz − mass({adduct_for_corr})'

            def _mk_candidate(counts_vec, rank, corrected, target):
                counts_d = {e: int(c) for e, c in zip(self.element_names, counts_vec) if c > 0}
                mass = float(sum(self.config['formulas']['atom_masses'][j] * c
                                 for j, c in enumerate(counts_vec)))
                err_ppm, within = None, None
                if target is not None and target > 0:
                    err_ppm = abs(mass - target) / target * 1e6
                    within = err_ppm < mass_tol_ppm
                return FormulaCandidate(
                    rank=rank, formula=counts_to_hill_formula(counts_d),
                    counts=counts_d, mass=mass, mass_error_ppm=err_ppm,
                    corrected=corrected, within_tolerance=within)

            direct_cand = _mk_candidate(direct.tolist(), 1, False, neutral_mass)
            candidates: List[FormulaCandidate] = []
            if mode in ('corrected', 'both'):
                if strategy == 'full':
                    topk_lists = mass_correct_formula_topk(
                        pred, torch.tensor([neutral_mass]),
                        atom_masses_dev, self.element_names,
                        max_delta=max_delta, mass_tol=mass_tol_ppm,
                        max_h_adjust=max_h_adjust, max_total_change=max_total_change,
                        tie_break=tie_break, topk=max(1, int(topk)),
                    )
                    for r, (vec, _err) in enumerate(topk_lists[0], start=1):
                        candidates.append(_mk_candidate(vec.tolist(), r, True, neutral_mass))
                else:  # greedy: single best only
                    best = correct_formula(
                        pred, torch.tensor([neutral_mass]),
                        atom_masses_dev, self.element_names,
                        strategy='greedy', max_delta=max_delta, mass_tol=mass_tol_ppm,
                        max_h_adjust=max_h_adjust, max_total_change=max_total_change,
                        tie_break=tie_break,
                    )
                    candidates.append(_mk_candidate(best.tolist(), 1, True, neutral_mass))
            if mode == 'direct':
                candidates = [direct_cand]

            results.append(PredictionResult(
                mode=mode,
                candidates=candidates,
                direct_formula=direct_formula,
                direct_counts=direct_counts,
                direct_raw_counts=raw_dict,
                adduct=p['adduct_str'],
                adduct_known=(p['adduct_idx'] != self.unknown_adduct_index),
                predicted_adduct=predicted_adduct,
                predicted_adduct_top3=adduct_top3,
                precursor_mz=p['precursor_mz'],
                neutral_mass=neutral_mass,
                correction_note=correction_note,
                n_peaks_input=p['n_input'],
                n_peaks_used=p['n'],
                warnings=warnings,
            ))
        return results
