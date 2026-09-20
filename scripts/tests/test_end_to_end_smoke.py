"""
End-to-end smoke test (self-contained, CPU, ~2 minutes).

Builds a tiny synthetic Spectraverse-format MGF file, then runs the full
formula-prediction pipeline with the real entry-point scripts:

    1. init_db.py                  (create SQLite schema)
    2. ingest_spectra.py           (parse MGF -> database)
    3. split_dataset.py            (train/test split by molecule)
    4. generate_dataset_config.py  (dataset statistics -> config JSON)
    5. train.py                    (2 epochs, formula-prediction target only)
    6. evaluate_model.py           (test-set metrics, incl. mass-corrected EM)

This mirrors the reproduction path described in docs/TRAINING_GUIDE.md,
but on synthetic data so that it runs anywhere without downloading
Spectraverse. MAGMa fragment trees and CDDD encodings are auxiliary
supervision sources and are intentionally NOT part of this test (the
formula-prediction objective does not need them).

Run from the repository root:

    python scripts/tests/test_end_to_end_smoke.py
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# A handful of small, unambiguous molecules (SMILES strings).
SMOKE_MOLECULES = [
    "CCO",                    # ethanol
    "CC(=O)O",                # acetic acid
    "c1ccccc1",               # benzene
    "CCN(CC)CC",              # triethylamine
    "OC(=O)c1ccccc1",         # benzoic acid
    "CC(C)O",                 # isopropanol
    "c1ccncc1",               # pyridine
    "CCOC(=O)C",              # methyl acetate... (ethyl? simple ester)
    "O=C(O)CC(O)(CC(=O)O)C(=O)O",  # citric acid
    "CS(C)=O",                # DMSO
    "CC(C)(C)O",              # tert-butanol
    "Oc1ccccc1",              # phenol
]

PROTON_MASS = 1.007276


def _build_mgf(mgf_path: Path) -> int:
    """Write a synthetic Spectraverse-style MGF. Returns record count."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    n_records = 0
    lines = []
    for i, smi in enumerate(SMOKE_MOLECULES):
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None, f"bad SMILES: {smi}"
        inchi = Chem.MolToInchi(mol)
        formula = rdMolDescriptors.CalcMolFormula(mol)
        mono = rdMolDescriptors.CalcExactMolWt(mol)

        for adduct, sign in (("[M+H]+", +1), ("[M-H]-", -1)):
            ion_mode = "positive" if sign > 0 else "negative"
            prec_mz = mono + sign * PROTON_MASS
            # Synthetic peaks: precursor + 4 fragments at fixed fractions.
            frags = [prec_mz * f for f in (0.90, 0.75, 0.55, 0.35)]
            peaks = [(prec_mz, 45.0)] + [(m, 100.0 * (1 - k * 0.2)) for k, m in enumerate(frags)]
            lines.append("BEGIN IONS")
            lines.append(f"TITLE=SMOKE{i:04d}{'P' if sign > 0 else 'N'}")
            lines.append(f"COMPOUND_NAME=smoke_{i}")
            lines.append(f"FORMULA={formula}")
            lines.append(f"SMILES={smi}")
            lines.append(f"INCHI={inchi}")
            lines.append(f"IONMODE={ion_mode}")
            lines.append(f"ADDUCT={adduct}")
            lines.append("MS_LEVEL=2")
            lines.append(f"CHARGE={1 if sign > 0 else -1}")
            lines.append("INSTRUMENT_TYPE=Orbitrap")
            lines.append(f"PRECURSOR_MZ={prec_mz:.5f}")
            lines.append(f"PEPMASS={prec_mz:.5f}")
            # CE is a tidy value, NCE a messy one -> parser treats CE as original.
            lines.append("COLLISION_ENERGY_1=35")
            lines.append("NORMALIZED_COLLISION_ENERGY_1=32.4567")
            lines.append(f"NUM_PEAKS={len(peaks)}")
            for m, inten in peaks:
                lines.append(f"{m:.5f} {inten:.1f}")
            lines.append("END IONS")
            n_records += 1

    mgf_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return n_records


def _run(cmd, cwd, env, step_name):
    print(f"\n=== [{step_name}] ===\n$ {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    # Echo the tail of the output for diagnostics.
    tail = (result.stdout or "")[-1500:]
    if tail.strip():
        print(tail)
    if result.returncode != 0:
        print(result.stderr[-3000:])
        raise SystemExit(f"[FAIL] step '{step_name}' exited with {result.returncode}")


def main():
    work = Path(tempfile.mkdtemp(prefix="mstoic_smoke_"))
    print(f"Smoke-test workspace: {work}")
    db = work / "smoke.db"
    config = work / "dataset_config.json"
    mgf = work / "smoke.mgf"
    out_dir = work / "outputs"

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env.setdefault("PYTHONUTF8", "1")
    py = sys.executable

    n = _build_mgf(mgf)
    print(f"Synthetic MGF written: {n} spectra from {len(SMOKE_MOLECULES)} molecules")

    _run([py, "scripts/ingest/init_db.py", "--db", str(db)], REPO_ROOT, env, "init_db")
    _run([py, "scripts/ingest/ingest_spectra.py",
          "--source", "Spectraverse", "--files", str(mgf), "--db", str(db)],
         REPO_ROOT, env, "ingest_spectra")
    _run([py, "scripts/preprocess/split_dataset.py",
          "--db", str(db), "--test-ratio", "0.25", "--seed", "42"],
         REPO_ROOT, env, "split_dataset")
    _run([py, "scripts/preprocess/generate_dataset_config.py",
          "--db", str(db), "--output", str(config),
          "--fingerprint-cache", str(work / "no-fp-cache"),
          "--fragment-cache", str(work / "no-ft-cache"),
          "--adduct-oversample-strategy", "none",
          "--composition-oversample-strategy", "none"],
         REPO_ROOT, env, "generate_dataset_config")

    cfg = json.loads(config.read_text(encoding="utf-8"))
    atom_types = cfg["formulas"]["atom_types"]
    print(f"Config OK: atom_types={atom_types}, "
          f"adducts={cfg['adducts']['from_spectra_table']}")

    # Formula-prediction-only training: all auxiliary-task weights are 0.
    _run([py, "scripts/training/train.py",
          "--db", str(db), "--config", str(config),
          "--split", "train", "--max-peaks", "32",
          "--fragment-cache", "", "--fingerprint-cache", "",
          "--hidden-dim", "64", "--num-layers", "2", "--num-heads", "4",
          "--num-soft-bins", "64", "--num-fourier-freqs", "8",
          "--epochs", "2", "--batch-size", "8", "--lr", "1e-3",
          "--warmup-epochs", "0", "--num-workers", "0",
          "--save-every", "1", "--eval-every", "1",
          "--lambda-fp", "0", "--lambda-atom", "0", "--lambda-adduct", "0",
          "--lambda-parent", "0", "--lambda-mass", "0",
          "--lambda-precursor-atom", "1.0", "--lambda-precursor-mass", "0",
          "--output-dir", str(out_dir)],
         REPO_ROOT, env, "train (2 epochs, formula-only)")

    # train.py appends "checkpoints"/"logs" subdirectories to --output-dir.
    ckpt = out_dir / "checkpoints" / "checkpoint_epoch_2.pt"
    if not ckpt.exists():
        raise SystemExit(f"[FAIL] checkpoint not found: {ckpt}")

    metrics_json = work / "smoke_metrics.json"
    _run([py, "scripts/evaluation/evaluate_model.py",
          "--checkpoint", str(ckpt), "--db", str(db), "--config", str(config),
          "--batch-size", "8", "--max-peaks", "32", "--workers", "0",
          "--fragment-cache", "", "--fingerprint-cache", "",
          "--output-metrics", str(metrics_json)],
         REPO_ROOT, env, "evaluate_model")

    metrics = json.loads(metrics_json.read_text(encoding="utf-8"))
    em_keys = [k for k in metrics if "exact_match" in k]
    print(f"\nMetric keys with exact_match: {em_keys}")
    if not em_keys:
        raise SystemExit("[FAIL] no exact_match metrics produced")

    print("\n[PASS] end-to-end smoke test completed.")
    print(f"  workspace kept at: {work}")


if __name__ == "__main__":
    main()
