"""Validate the inference interface against the published evaluation numbers.

Runs MStoicPredictor end-to-end on the CASMI 2022 and Internal Standard
databases (raw DB rows -> predictor, no SpectrumDataset inside the predictor)
and checks two layers of consistency:

1. **Preprocessing parity (strict gate)**: for every spectrum, the tensors
   produced by ``MStoicPredictor._preprocess_peaks`` must be identical to
   ``SpectrumDataset.__getitem__`` (mz, intensity, precursor_mask, n_peaks).

2. **Metric parity vs. reference logs**: direct and mass-corrected exact match
   must reproduce the reference evaluation logs
   (F:\\Project\\SpecMolModel6\\outputs\\logs\\v43-no-anchor\\eval_epoch_200_on_*.txt;
   the released model is the FINAL epoch-200 checkpoint, not the best-metric
   one, to avoid any best-checkpoint selection bias):

       CASMI 2022 (n=499):  direct EM 0.2325, corrected EM 0.7956
       Internal Std (n=124): direct EM 0.1855, corrected EM 0.6694

   Tolerance: ±1 sample. The reference logs were produced by batch evaluation
   whose padding width depends on batch composition (the model's
   DeltaEmbedding pools padding columns without a mask, so the single
   longest spectrum of each batch runs unpadded). This predictor pads every
   spectrum to max_peaks deterministically instead; the two conventions differ
   only for those batch-max spectra (2/499 on CASMI e200: raw-count deviation
   ~0.17 on exactly the batch-max spectra), which can flip one borderline
   rounding — observed: CASMI corrected 396/499 (0.7936) vs reference 397/499.

Usage (from the repo root):
    PYTHONPATH=. python scripts/evaluation/validate_predictor_parity.py \
        --casmi-db F:/Project/SpecMolModel6/data/database/casmi-2022.db \
        --internal-db F:/Project/SpecMolModel6/data/database/internal_standard_1.db
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.spectrum_dataset import SpectrumDataset
from src.inference import MStoicPredictor
from src.inference.predictor import default_max_delta

# Reference numbers from the epoch-200 evaluation logs (see module docstring).
REFERENCE = {
    'casmi2022': {'n': 499, 'direct_em': 0.2325, 'corrected_em': 0.7956},
    'internal_standard_1': {'n': 124, 'direct_em': 0.1855, 'corrected_em': 0.6694},
}


def _exact_match(pred_counts: np.ndarray, tgt_counts: np.ndarray) -> bool:
    """MetricsCollector exact-match definition (element_active mask)."""
    pred_r = np.round(pred_counts)
    tgt_r = np.round(tgt_counts)
    active = (tgt_r > 0) | (pred_r > 0)
    diff_ok = (np.abs(pred_r - tgt_r) == 0)
    return bool(((diff_ok) | (~active)).all())


def validate_dataset(name: str, db_path: str, predictor: MStoicPredictor,
                     config_path: str, max_peaks: int) -> dict:
    print(f'\n=== {name}: {db_path} ===')
    dataset = SpectrumDataset(
        db_path=db_path,
        config_path=config_path,
        split='test',
        max_peaks=max_peaks,
        fragment_cache_dir='data/processed/fragment-tree-cache',  # absent -> DB fallback
        use_fragment_cache=True,
        fingerprint_cache_dir=None,
    )

    spectra = []
    targets = []          # rounded target counts (K,) or None if unusable
    n_parity_fail = 0
    for idx in range(len(dataset)):
        item = dataset[idx]
        raw = dataset._query_spectrum_data(item['spectrum_id'])

        # Predictor input from raw fields (the point of the interface:
        # no database needed at prediction time)
        ce = raw['collision_energy']
        spectra.append(dict(
            mz=[p[0] for p in raw['peaks']],
            intensity=[p[1] for p in raw['peaks']],
            precursor_mz=raw['precursor_mz'],
            adduct=raw['adduct'] or None,
            collision_energy=None if ce < 0 else ce,
            is_nce=bool(raw['is_nce']),
            ion_mode=int(raw['ion_mode']),
        ))

        # --- Strict preprocessing parity gate ---
        mz_arr, int_arr, pmask, n = predictor._preprocess_peaks(
            [p[0] for p in raw['peaks']], [p[1] for p in raw['peaks']],
            raw['precursor_mz'])
        ok = (
            n == item['num_peaks']
            and np.array_equal(mz_arr[:n], item['mz'][:n].numpy())
            and np.array_equal(int_arr[:n], item['intensity'][:n].numpy())
            and np.array_equal(pmask[:n], item['precursor_mask'][:n].numpy())
        )
        if not ok:
            n_parity_fail += 1
            if n_parity_fail <= 3:
                print(f'  [PARITY FAIL] spectrum_id={item["spectrum_id"]} '
                      f'n={n} vs {item["num_peaks"]}')

        # Target counts at the precursor position (DB formula fallback path)
        pmask_item = item['precursor_mask'][:item['num_peaks']]
        if item['atom_counts'] is not None and pmask_item.any():
            p_idx = int(pmask_item.long().argmax().item())
            tgt = item['atom_counts'][p_idx].numpy()
            targets.append(tgt if tgt.sum() > 0 else None)
        else:
            targets.append(None)

    if n_parity_fail:
        raise AssertionError(f'{name}: preprocessing parity failed for '
                             f'{n_parity_fail}/{len(dataset)} spectra')
    print(f'  preprocessing parity: OK ({len(dataset)} spectra, tensors identical)')

    results = predictor.predict_batch(spectra, mode='both', topk=5)

    n = direct_hits = corr_hits = 0
    topk_hits = 0
    mismatches = []
    for res, tgt in zip(results, targets):
        if tgt is None:
            continue
        n += 1
        element_names = predictor.element_names
        direct_vec = np.array([res.direct_counts.get(e, 0) for e in element_names],
                              dtype=np.float64)
        corr_vec = np.array([res.candidates[0].counts.get(e, 0) for e in element_names],
                            dtype=np.float64)
        # NOTE: direct EM must be computed from the ROUNDED RAW counts.
        # res.direct_counts is already the rounded raw prediction.
        d_hit = _exact_match(direct_vec, tgt)
        c_hit = _exact_match(corr_vec, tgt)
        direct_hits += int(d_hit)
        corr_hits += int(c_hit)
        if any(_exact_match(np.array([c.counts.get(e, 0) for e in element_names],
                                     dtype=np.float64), tgt)
               for c in res.candidates):
            topk_hits += 1
        if not c_hit:
            tgt_formula = {e: int(round(v)) for e, v in zip(element_names, tgt) if v > 0}
            mismatches.append((res.direct_formula, res.candidates[0].formula,
                               str(tgt_formula)))

    direct_em = direct_hits / n
    corr_em = corr_hits / n
    topk_em = topk_hits / n
    ref = REFERENCE[name]
    print(f'  n={n} (reference n={ref["n"]})')
    print(f'  direct EM:    {direct_em:.4f}  (reference {ref["direct_em"]:.4f})')
    print(f'  corrected EM: {corr_em:.4f}  (reference {ref["corrected_em"]:.4f})')
    print(f'  top-5 corrected EM: {topk_em:.4f}  (new capability — no reference)')
    return {
        'n': n, 'direct_em': direct_em, 'corrected_em': corr_em,
        'topk_em': topk_em, 'reference': ref,
        'n_mismatch': len(mismatches), 'mismatches': mismatches[:10],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--casmi-db', default='F:/Project/SpecMolModel6/data/database/casmi-2022.db')
    ap.add_argument('--internal-db', default='F:/Project/SpecMolModel6/data/database/internal_standard_1.db')
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--config', default=None)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    predictor = MStoicPredictor(checkpoint=args.checkpoint, config=args.config,
                                device=args.device)
    config_path = str(predictor.config_path)
    print(f'max_peaks={predictor.max_peaks}, device={predictor.device}')

    all_ok = True
    for name, db in [('casmi2022', args.casmi_db),
                     ('internal_standard_1', args.internal_db)]:
        if not Path(db).exists():
            print(f'[SKIP] {name}: {db} not found')
            continue
        summary = validate_dataset(name, db, predictor, config_path,
                                   predictor.max_peaks)
        ref = summary['reference']
        checks = [
            ('n', summary['n'], ref['n'], 0),
            ('direct_em', summary['direct_em'], ref['direct_em'], 0.0021),      # ±1 sample
            ('corrected_em', summary['corrected_em'], ref['corrected_em'], 0.0021),
        ]
        for label, got, want, tol in checks:
            ok = abs(got - want) <= tol
            all_ok &= ok
            print(f'  [{name}] {label}: {got} vs reference {want} '
                  f'-> {"OK" if ok else "MISMATCH"}')

    print('\n' + ('ALL CHECKS PASSED' if all_ok else 'CHECKS FAILED'))
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
