# MStoic — MS/MS-to-Formula Prediction

Source code accompanying the manuscript **"MStoic: ..."** (formula prediction
from tandem mass spectra with a Transformer encoder plus a zero-cost,
mass-degeneracy-aware formula correction post-processor).

The model is an 8-layer Transformer over a continuous peak encoding
(soft m/z binning + Fourier features + pairwise Δm/z + intensity), trained on
the [Spectraverse](https://doi.org/10.5281/zenodo.17252773) library
(~489k MS/MS spectra, 44,237 unique molecules; Gupta et al., *Anal. Chem.* 2026,
DOI: 10.1021/acs.analchem.5c06256). The released checkpoint corresponds to the
main model reported in the paper ("v43", best epoch 187, 7.9M parameters).

## Repository layout

```
src/
  data/                 spectrum dataset (SQLite-backed), adduct normalization,
                        molecular encoder adapters (CDDD, optional)
  models/               peak encoder (soft-bin/Fourier/delta), Transformer encoder,
                        prediction heads, multi-task loss, checkpoint helpers
  evaluation/           metrics collector and the formula correction post-processor
  training/             checkpoint I/O
scripts/
  parsers/              MGF/CSV parsers (Spectraverse, CASMI 2022, MassSpecGym,
                        in-house standards)
  ingest/               SQLite database construction
  preprocess/           dataset config statistics, train/test split,
                        optional MAGMa fragment-tree and CDDD encoding generation
  training/train.py     training entry point (single GPU / CPU / DDP)
  evaluation/           evaluate_model.py, dump_per_sample_preds.py
  tests/                unit tests + self-contained end-to-end smoke test
checkpoints/
  mstoic_v43_checkpoint_best.pt   pretrained weights (paper main model)
docs/
  TRAINING_GUIDE.md               full reproduction guide
  example_dataset_config.json     the exact dataset config used for the paper model
  v43_train_command.txt           the exact training command used for the paper model
```

## Installation

Python 3.11/3.12, then:

```bash
pip install -r requirements.txt
```

Core dependencies: PyTorch (>= 2.0), RDKit, NumPy, TensorBoard. The optional
auxiliary-supervision data generators additionally require MAGMa
(`pip install Magma`) and a PyTorch port of CDDD (see the training guide).

## Quick start (self-contained, ~2 minutes on CPU)

The end-to-end smoke test builds a tiny synthetic Spectraverse-format dataset
and runs the whole pipeline — database, split, config, 2-epoch training, and
evaluation with formula correction:

```bash
python scripts/tests/test_end_to_end_smoke.py
python scripts/tests/test_formula_correction.py   # unit tests for the corrector
```

## Reproducing the paper model

See **[docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md)** for the full pipeline:
Spectraverse download → SQLite ingestion → train/test split → dataset config →
(optional) MAGMa / CDDD auxiliary data → training → evaluation.

A note on auxiliary supervision: the paper model is trained with auxiliary
fragment-tree (MAGMa) and CDDD-prediction tasks, but **the formula-prediction
objective does not require them** — setting the corresponding loss weights to
zero (`--lambda-fp 0 --lambda-atom 0 --lambda-adduct 0 --lambda-parent 0
--lambda-mass 0`) yields a pure formula-prediction setup. The generation
scripts are shipped and documented regardless (training guide, §4).

## Pretrained checkpoint

`checkpoints/mstoic_v43_checkpoint_best.pt` (best epoch = 187, selected by
mass-corrected exact match on the validation signal). Rebuild and run it with:

```python
import json, torch
from src.models.checkpoint_utils import build_ms_encoder_from_checkpoint

ckpt = torch.load('checkpoints/mstoic_v43_checkpoint_best.pt', map_location='cpu')
config = json.load(open('docs/example_dataset_config.json'))
model = build_ms_encoder_from_checkpoint(ckpt, config, fp_dim=512,
                                         fp_output_type='continuous', device='cpu')
```

For benchmark evaluation, point `scripts/evaluation/evaluate_model.py` at a
database built from the corresponding parser (see the training guide, §6).

## Single-spectrum prediction (no database needed)

`MStoicPredictor` wraps the full inference pipeline — peak preprocessing
(identical to the evaluation path), model forward pass, and optional
mass-constrained formula correction — for ad-hoc spectra:

```python
from src.inference import MStoicPredictor

predictor = MStoicPredictor()   # bundled checkpoint + config, auto device
result = predictor.predict(
    mz=[60.02, 73.04, 147.07],
    intensity=[40.0, 100.0, 12.0],
    precursor_mz=180.0634,
    adduct='[M+H]+',            # None / 'Unknown' natively supported
    collision_energy=20.0,      # None -> learnable unknown-CE embedding
    mode='corrected',           # 'direct' | 'corrected' | 'both'
    topk=5,                     # mass-degenerate alternatives (corrected mode)
)
for c in result.candidates:
    print(c.rank, c.formula, f'{c.mass_error_ppm:.2f} ppm')
```

Command line (MGF file or inline peak list):

```bash
python scripts/predict_formula.py --mgf my_spectrum.mgf --adduct "[M+H]+"
python scripts/predict_formula.py --precursor-mz 180.0634 --adduct "[M+H]+" \
    --peaks "60.0213:40 73.0290:100 180.0634:5"
```

Correction parameters default to the evaluation pipeline's values
(`mass_tol_ppm=20`, per-element `max_delta` [C/O/N:2, others:1],
`max_h_adjust=10`, `max_total_change=4`, `strategy='full'`, `tie_break='l1'`)
and are overridable per call. See **[docs/INFERENCE.md](docs/INFERENCE.md)**
for the full API. Consistency with the published evaluation numbers is
locked by `scripts/evaluation/validate_predictor_parity.py` and
`scripts/tests/test_predictor.py`.

## Notes

- Anchor conditioning (`src/models/anchor/`) and the query-transformer /
  adduct-conditioned head variants are implemented and selectable via CLI
  flags, but were **not** used in the final paper model (no-anchor,
  CLS read-out); they are kept for completeness.
- All dataset-dependent dimensions (element list, adduct lists, loss weights)
  are read from the generated `dataset_config.json` — regenerate it whenever
  the underlying database changes.
