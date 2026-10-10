# Inference Guide — Single-Spectrum Formula Prediction

`MStoicPredictor` (`src/inference/predictor.py`) is the user-facing prediction
interface: one class that loads a checkpoint + dataset config at construction
and predicts the molecular formula directly from an MS/MS peak list — no
SQLite database required.

```python
from src.inference import MStoicPredictor

predictor = MStoicPredictor()          # defaults to the bundled paper model
result = predictor.predict(
    mz=[60.0213, 73.0290, 147.0650],
    intensity=[40.0, 100.0, 12.0],
    precursor_mz=180.0634,
    adduct='[M+H]+',
    collision_energy=20.0,
    mode='corrected',
    topk=5,
)
for c in result.candidates:
    print(c.rank, c.formula, c.mass, f'{c.mass_error_ppm:.2f} ppm')
```

## Constructor

| argument | default | meaning |
|---|---|---|
| `checkpoint` | `checkpoints/mstoic_full+_e200.pt` — download from [huggingface.co/mologpi/MStoic](https://huggingface.co/mologpi/MStoic) | training checkpoint (`.pt`) |
| `config` | `docs/example_dataset_config.json` | dataset config matching the checkpoint |
| `device` | `'auto'` | `'cpu'` / `'cuda'` / `'auto'` |
| `max_peaks` | from checkpoint args (published model: 100) | peak-table size |
| `mass_tol_ppm` | `20.0` | correction mass tolerance (ppm) |
| `max_delta` | per element: C/O/N→2, others→1 | correction search radius |
| `max_h_adjust` | `10` | max |ΔH| in correction |
| `max_total_change` | `4` | Σ\|Δ\| budget over non-H elements |
| `strategy` | `'full'` | `'full'` (enumeration) or `'greedy'` |
| `tie_break` | `'l1'` | candidate tie-break: `'l1'` or `'dbe'` |

All correction defaults are exactly the values used by the evaluation
pipeline (`src/evaluation/metrics.py` → `correct_formula`), so the default
`mode='corrected'` rank-1 result reproduces the paper's "mass-corrected"
numbers. Every correction parameter can also be overridden per `predict()`
call.

## `predict()` inputs

| argument | required | meaning |
|---|---|---|
| `mz`, `intensity` | yes | peak lists (equal length, ≥ 1 peak) |
| `precursor_mz` | yes | observed precursor ion m/z |
| `adduct` | no | e.g. `'[M+H]+'`; `None`/`'Unknown'` → unknown-adduct bucket |
| `collision_energy` | no | raw CE (or NCE if `is_nce=True`); `None` → unknown-CE embedding |
| `is_nce` | no | collision energy is a normalized CE (default `False`) |
| `ion_mode` | no | `'positive'`/`'negative'`; default inferred from the adduct sign |
| `mode` | no | `'direct'` / `'corrected'` / `'both'` (default `'corrected'`) |
| `topk` | no | candidates to return (default 5) |
| `neutral_mass` | no | explicit correction target, overrides the m/z − adduct derivation |
| `use_predicted_adduct_for_correction` | no | unknown adduct: use the model-predicted adduct for the mass correction |

Peak preprocessing inside the predictor replicates the evaluation path of
`SpectrumDataset.__getitem__` exactly: precursor selection (strongest peak
within 0.02 Da; a virtual zero-intensity precursor peak is appended when
absent), intensity-based truncation to `max_peaks − 1` + precursor, m/z
ascending sort, and base-peak normalization.

> **Padding convention.** The released model's `DeltaEmbedding` pools pairwise
> m/z differences *without* a padding mask, so zero-padding columns act as a
> virtual m/z-0 peak. The checkpoint was trained and evaluated on padded
> batches; to reproduce the published numbers deterministically, the predictor
> always pads every spectrum to exactly `max_peaks` columns. This makes
> single-spectrum and batched prediction bit-identical (verified on CASMI
> 2022: 0/130 formula differences between `predict()` and `predict_batch()`).
> Residual difference vs. the batch-32 reference logs: ≤1 sample (CASMI e200:
> 396 vs 397 corrected hits), because the reference protocol's padding width
> depends on batch composition — the longest spectrum of each batch runs
> unpadded there. The deterministic convention here is the reproducible one.

## Output modes and top-k semantics

- **`direct`**: the raw network output, rounded to integer atom counts. Only
  one formula is defined, so `candidates` has length 1.
- **`corrected`**: mass-constrained correction toward the neutral mass
  (`precursor_mz − adduct mass correction`, or `neutral_mass` if given).
  `candidates` holds up to `topk` formulas: rank 1 is identical to the
  evaluation pipeline's corrected formula (including the H±1 fast path);
  ranks 2..k are the remaining mass-degenerate candidates that satisfy all
  constraints, sorted by (mass error, L1 distance to the raw prediction).
- **`both`**: corrected top-k in `candidates`; the direct result is always
  available as `result.direct_formula` / `result.direct_counts`.

Each `FormulaCandidate` carries `rank`, `formula` (Hill-ordered), `counts`,
`mass`, `mass_error_ppm` and `within_tolerance`. The result additionally
reports `predicted_adduct` + `predicted_adduct_top3` (from the model's adduct
classification head), the neutral mass actually used for correction, and a
`warnings` list (e.g. unrecognized adduct forms mapped to the unknown bucket).

### Unknown adduct forms

The model natively supports unknown adducts (a dedicated `Unknown` embedding
bucket). With `adduct=None` the correction conventionally assumes
neutral mass ≈ precursor m/z (same convention as the evaluation pipeline) and
adds a warning; pass `neutral_mass=` when the neutral mass is known, or set
`use_predicted_adduct_for_correction=True` to derive it from the model's own
adduct prediction.

## Batch prediction and MGF

```python
results = predictor.predict_batch([
    {'mz': [...], 'intensity': [...], 'precursor_mz': 180.06, 'adduct': '[M+H]+'},
    {'mz': [...], 'intensity': [...], 'precursor_mz': 250.12},   # unknown adduct
], mode='corrected', topk=5)
```

```python
from src.inference import read_mgf
spectra = read_mgf('my_spectra.mgf')   # PEPMASS / CHARGE / ADDUCT / CE headers
results = predictor.predict_batch(spectra)
```

CLI equivalent: `scripts/predict_formula.py` (see `--help`).

## Validation

- `scripts/tests/test_predictor.py` — unit tests (top-k rank-1 identity vs.
  `mass_correct_formula`, candidate sorting/dedup, unknown-adduct path,
  batch/single consistency, MGF round-trip). Self-contained, ~1 min.
- `scripts/evaluation/validate_predictor_parity.py` — end-to-end parity on
  CASMI 2022 (n=499) and Internal Standard (n=124): preprocessing tensors are
  asserted identical to `SpectrumDataset.__getitem__` for every spectrum, and
  direct / corrected exact match reproduce the reference evaluation logs
  (CASMI 0.2325 / 0.7956; IS 0.1855 / 0.6694 — final epoch 200).
