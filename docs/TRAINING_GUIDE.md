# MStoic — Training & Reproduction Guide

This guide walks through the full pipeline, from raw Spectraverse download to
the evaluated model. All commands assume the repository root as the working
directory and `PYTHONPATH=.` (Windows cmd: `set PYTHONPATH=.`;
bash: `export PYTHONPATH=.`).

If you only want to check that the code runs on your machine, skip to
**§7 (smoke test)** — it exercises the entire pipeline on synthetic data.

---

## 1. Environment

```bash
python -m venv venv          # Python 3.11 / 3.12
source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Core: `torch >= 2.0`, `rdkit`, `numpy`, `tensorboard` (training logs),
`pytest` (tests). Optional (only for the auxiliary-supervision data in §4):
`Magma` (fragment trees) and a PyTorch port of `cddd` (molecular encodings).

---

## 2. Data: Spectraverse

> **Prebuilt databases** are distributed on Hugging Face (files at the repo
> root): `casmi-2022-test.db` (CASMI 2022 benchmark),
> `massspecgym-test.db` (MassSpecGym benchmark), and
> `spectraverse-train-test.db` (Spectraverse including the training split):
> `hf download mologpi/MStoic-train-test --repo-type dataset --local-dir data/database`
> — with those, you can skip §2–§3 entirely; pass the corresponding file to the
> scripts via `--db` (e.g. `--db data/database/spectraverse-train-test.db`).
> The steps below remain the reference for rebuilding from the raw upstream
> files.

Download the Spectraverse MGF (488,630 MS/MS spectra, 44,237 unique molecules;
Gupta et al., *Anal. Chem.* 2026, DOI: 10.1021/acs.analchem.5c06256):

- Zenodo record (upstream dataset): https://doi.org/10.5281/zenodo.17252773

Place the MGF under `data/raw/spectraverse/`, e.g.
`data/raw/spectraverse/spectraverse-1.0.1.mgf`.

The parser (`scripts/parsers/spectraverse_parser.py`) streams the MGF, keeps
records with a valid SMILES and a non-empty peak list, normalizes collision
energy (Spectraverse carries both CE and NCE variants; the parser detects
which one is the instrument-original value), and computes the monoisotopic
mass and formula from the SMILES with RDKit.

---

## 3. Build the training database

```bash
# 3.1 create the SQLite schema
python scripts/ingest/init_db.py --db data/database/spectraverse.db

# 3.2 ingest the MGF (molecules + spectra; ~hours for the full file)
python scripts/ingest/ingest_spectra.py \
    --source Spectraverse \
    --files data/raw/spectraverse/spectraverse-1.0.1.mgf \
    --db data/database/spectraverse.db \
    --batch-size 1000

# 3.3 molecule-identity train/test split (90/10 by default, seed 42).
#     Split is by molecule (InChIKey), not by spectrum: all spectra of one
#     molecule land in the same split.
python scripts/preprocess/split_dataset.py \
    --db data/database/spectraverse.db --test-ratio 0.1 --seed 42

# 3.4 dataset statistics -> config JSON (element list, element statistics
#     and loss weights, adduct lists and oversampling factors, ...).
#     Everything dataset-dependent is derived here; never hard-coded.
python scripts/preprocess/generate_dataset_config.py \
    --db data/database/spectraverse.db \
    --output data/configs/dataset_config.json \
    --fragment-cache data/processed/fragment-tree-cache \
    --fingerprint-cache data/processed/cddd-encoding/spectraverse
```

Notes on 3.4:

- The two cache directories may not exist yet — the config generator treats
  them as empty and fills the corresponding sections with defaults. Re-run
  this step *after* generating the auxiliary data (§4) so the config picks
  them up (for CDDD also pass `--encoding-config
  data/processed/cddd-encoding/spectraverse/molecular_encoding_config.json`).
- `--adduct-oversample-strategy {none,sqrt,linear,log}` and
  `--composition-oversample-strategy {none,sqrt,linear,log}` control the
  long-tail reweighting stored in the config (used by the training
  `WeightedRandomSampler`). The paper model was trained with the config in
  `docs/example_dataset_config.json` (sqrt adduct oversampling, composition
  statistics enabled).

---

## 4. Optional: auxiliary-supervision data (MAGMa + CDDD)

The paper model adds two auxiliary tasks on top of formula prediction:
fragment-tree annotation targets (MAGMa) and CDDD molecular-embedding
regression. **Neither is required for the formula-prediction objective
itself** — see §5.2 for the formula-only configuration. The generation
scripts are shipped here for completeness.

### 4.1 MAGMa fragment trees

Requires MAGMa (tested with Magma 1.3.1). **Note:** upstream MAGMa
(`pip install Magma`) targets a very old Python; we use our own ported version.
A standalone package/repository of the port will be published separately at
<https://github.com/mologpi/MAGMa> (placeholder link — to be activated on
release). One spectrum is
annotated at a time (substructure-based fragment assignment), so this step is
the slowest part of data preparation; it parallelizes over CPU cores.

```bash
# 4.1.1 annotate all MS2 spectra in the database -> per-spectrum JSON cache
python scripts/preprocess/build_fragment_trees.py \
    --db data/database/spectraverse.db \
    --output-dir data/processed/fragment-tree-cache \
    --max-bonds 3 --max-water-losses 1 --mz-ppm 10 --mz-abs 0.01 \
    --workers 24            # --limit N for a trial run

# 4.1.2 (optional) also write the trees into the DB column fragment_tree_json.
#     Training reads the cache directory (--fragment-cache), so this step is
#     only needed if you want the trees inside the database itself.
python scripts/preprocess/ingest_fragment_trees.py \
    --trees-dir data/processed/fragment-tree-cache \
    --db data/database/spectraverse.db
```

### 4.2 CDDD molecular encodings

Requires a PyTorch port of CDDD (Winter et al., 2019;
https://github.com/jrwnter/cddd) providing `cddd.inference.InferenceModel`,
and the converted weights (`pytorch_weights.npz` + `hparams.json`) in a model
directory. The encodings are computed once per unique molecule (SMILES) and
cached as per-molecule pickle files.

```bash
python scripts/preprocess/generate_molecular_encodings.py \
    --db-path data/database/spectraverse.db \
    --output-dir data/processed/cddd-encoding/spectraverse \
    --encoder-type cddd --model-dir data/cddd-checkpoints \
    --device cuda --workers 4 --batch-size 500
```

The script also writes `molecular_encoding_config.json` (dimension 512,
output type `continuous`); pass it to `generate_dataset_config.py
--encoding-config` so the dataset config reflects the 512-dim CDDD target.

---

## 5. Training

### 5.1 Paper model (mstoic_full+, auxiliary tasks enabled)

The exact command is stored in `docs/published_model_train_command.txt`:

```bash
python scripts/training/train.py \
    --db data/database/spectraverse.db \
    --config data/configs/dataset_config.json \
    --split train --max-peaks 100 \
    --fragment-cache data/processed/fragment-tree-cache \
    --fingerprint-cache data/processed/cddd-encoding/spectraverse \
    --hidden-dim 256 --num-layers 8 --num-heads 8 \
    --num-soft-bins 256 --num-fourier-freqs 24 --dropout 0.1 \
    --epochs 200 --batch-size 36 --lr 1e-4 --warmup-epochs 1 \
    --adduct-mask-prob 0.3 --ce-mask-prob 0.3 \
    --save-every 1 --eval-every 1 --num-workers 24 \
    --lambda-adduct 0.1 --lambda-mass 0 --lambda-parent 2.0 \
    --lambda-precursor-atom 1.0 --lambda-precursor-mass 0.0 \
    --mz-jitter-ppm 20 --intensity-noise-ratio 0.1 \
    --edge-composition-threshold 20 \
    --best-metric precursor_formula_corrected/exact_match \
    --output-dir outputs/mstoic_full+
```

Key points:

- Peak cap: 100 peaks/spectrum (intensity-ranked truncation).
- Augmentation: m/z jitter ±20 ppm, multiplicative intensity noise ±10 %,
  adduct/CE input masking (p = 0.3) so the model learns the "unknown
  condition" embedding.
- `--best-metric precursor_formula_corrected/exact_match` selects the best
  checkpoint by mass-corrected formula exact match instead of validation loss.
  Note: the released weights are the FINAL epoch (200) checkpoint, not the
  best-metric one — reporting the final epoch avoids any best-checkpoint
  selection bias.
- Output: `outputs/mstoic_full+/checkpoints/checkpoint_epoch_{N}.pt` and
  `checkpoint_best.pt`, TensorBoard logs under `outputs/mstoic_full+/logs/`.
- Multi-GPU: launch with `torchrun --nproc_per_node=K` (DDP is built in).
- Resume: `--resume outputs/mstoic_full+/checkpoints/checkpoint_epoch_N.pt`
  (architecture is restored from the checkpoint; `--override-lr` /
  `--override-epochs` adjust the schedule).

### 5.2 Formula-prediction-only variant (no MAGMa / CDDD needed)

Set all auxiliary loss weights to zero and omit the cache arguments:

```bash
python scripts/training/train.py \
    --db data/database/spectraverse.db \
    --config data/configs/dataset_config.json \
    --split train --max-peaks 100 \
    --hidden-dim 256 --num-layers 8 --num-heads 8 \
    --num-soft-bins 256 --num-fourier-freqs 24 --dropout 0.1 \
    --epochs 200 --batch-size 36 --lr 1e-4 --warmup-epochs 1 \
    --lambda-fp 0 --lambda-atom 0 --lambda-adduct 0 \
    --lambda-parent 0 --lambda-mass 0 \
    --lambda-precursor-atom 1.0 --lambda-precursor-mass 0.0 \
    --mz-jitter-ppm 20 --intensity-noise-ratio 0.1 \
    --best-metric precursor_formula_corrected/exact_match \
    --output-dir outputs/formula-only
```

The dataset transparently handles missing fragment-tree / CDDD caches
(`has_fragment_tree=False`, no fingerprint target); with zero weights the
auxiliary heads contribute no gradient.

---

## 6. Evaluation

### 6.1 Held-out Spectraverse test split

```bash
python scripts/evaluation/evaluate_model.py \
    --checkpoint outputs/mstoic_full+/checkpoints/checkpoint_epoch_200.pt \
    --db data/database/spectraverse.db \
    --config data/configs/dataset_config.json \
    --batch-size 32 --max-peaks 100 \
    --fragment-cache data/processed/fragment-tree-cache \
    --fingerprint-cache data/processed/cddd-encoding/spectraverse \
    --output-metrics eval_spectraverse.json
```

Reports, among others: raw (direct) formula exact match, per-element
accuracy, **mass-corrected exact match** (the correction post-processor of
`src/evaluation/formula_correction.py`: full combinatorial enumeration with
budget 4, DBE / H:C / valence feasibility filtering, H±1 fast path,
20 ppm mass tolerance, adduct-aware mass correction), and slices by adduct
and instrument type. For the paper model this yields 24.88 % direct and
78.28 % corrected exact match on the 48,622-spectrum test split.

### 6.2 External test sets (CASMI 2022, MassSpecGym, in-house standards)

Build one small database per test set with the corresponding parser, e.g.:

```bash
python scripts/ingest/init_db.py --db data/database/casmi-2022.db
python scripts/ingest/ingest_spectra.py --source CASMI \
    --files data/raw/casmi2022/<challenge_csvs...> --db data/database/casmi-2022.db
```

`SOURCE_CONFIG` in `scripts/ingest/ingest_spectra.py` marks CASMI spectra as
`is_test=True`; for the in-house standards set, use
`scripts/ingest/mark_internal_test.py --internal-db ... --reference-db
data/database/spectraverse.db` to flag molecules that do **not** overlap the
training split (overlap is judged by InChIKey first block). Then evaluate with
the same command as §6.1, pointing `--db` at the test-set database.

For adduct forms never seen in training (multiple charges, dimers, in-source
losses), add `--enable-adduct-transform`: the precursor m/z is algebraically
mapped onto the closest trained adduct form before inference
(`ADDUCT_TRANSFORM` in `src/data/spectrum_dataset.py`).

### 6.3 Per-sample raw predictions

`scripts/evaluation/dump_per_sample_preds.py --checkpoint ... --db ...
--config ... --output preds.npz` writes per-spectrum raw and corrected
predictions (element names, formulas, targets, spectrum ids) for downstream
analysis.

---

## 7. Smoke test (no downloads, ~2 min, CPU)

```bash
python scripts/tests/test_end_to_end_smoke.py
```

This builds 24 synthetic Spectraverse-format spectra from 12 small molecules
in a temp directory and runs §3 → §5.2 (2 epochs) → §6.1 end to end,
asserting that a checkpoint and exact-match metrics are produced.
`scripts/tests/test_formula_correction.py` unit-tests the correction
post-processor (14 tests).

---

## 8. Troubleshooting

| Symptom | Likely cause |
|---|---|
| `fp/samples = 0` warning in evaluation | CDDD/fingerprint cache dir missing — expected for formula-only runs |
| Fragment-tree losses all zero | `--fragment-cache` not generated (§4.1); harmless for formula-only training |
| `element ... not in atom_types` | config regenerated from a different database — regenerate config and retrain |
| DataLoader pickling error on Windows | use `--num-workers 0` (collate is a closure) |
| Checkpoint shape mismatch on resume | architecture args differ from checkpoint; the training script restores architecture from the checkpoint automatically and warns |
