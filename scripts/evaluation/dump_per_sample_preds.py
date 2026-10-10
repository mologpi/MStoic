"""
Per-sample formula prediction dump for statistical comparison (E22 encoding ablation).

Loads a checkpoint (complex- or simple-encoding auto-detected from state dict),
runs inference on a given DB's test split, applies the standard mass correction,
and dumps per-sample predictions to .npz for downstream stats (Wilson CI, McNemar).

Usage:
    PYTHONPATH=. python scripts/tests/dump_per_sample_preds.py \
        --checkpoint outputs/checkpoints/mstoic_full+/checkpoint_epoch_200.pt \
        --db data/database/internal_standard_1.db \
        --config data/configs/dataset_config_cddd_edge.json \
        --output outputs/analysis/per_sample/mstoic_internal.npz
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, '.')

from src.data.spectrum_dataset import SpectrumDataset
from src.models.checkpoint_utils import build_ms_encoder_from_checkpoint as build_model
from src.evaluation.formula_correction import correct_formula, spectra_adduct_mass_correction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--db', default='data/database/internal_standard_1.db')
    parser.add_argument('--config', default='data/configs/dataset_config_cddd_edge.json')
    parser.add_argument('--output', required=True)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--max-peaks', type=int, default=100)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    device = torch.device(args.device)
    with open(args.config, 'r', encoding='utf-8') as f:
        config = json.load(f)

    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    print(f"  epoch={checkpoint.get('epoch')}")

    # Dataset: no fingerprint cache needed for formula head inference
    dataset = SpectrumDataset(
        db_path=args.db,
        config_path=args.config,
        split='test',
        max_peaks=args.max_peaks,
        fragment_cache_dir='data/processed/fragment-tree-cache',
        use_fragment_cache=True,
        fingerprint_cache_dir=None,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        collate_fn=dataset.get_collate_fn(), num_workers=0)
    print(f"  test samples: {len(dataset)}")

    fp_dim = getattr(dataset, 'fp_dim', config['fingerprints']['dimension'])
    fp_output_type = getattr(dataset, 'fp_output_type', 'count')
    model = build_model(checkpoint, config, fp_dim, fp_output_type, device)

    element_names = config['formulas']['atom_types']
    atom_masses = torch.tensor(config['formulas']['atom_masses'], dtype=torch.float32)

    out = {k: [] for k in ['pred_raw', 'target', 'precursor_mz']}
    meta = {'adduct': [], 'spectrum_id': [], 'formula': []}

    with torch.no_grad():
        for batch in loader:
            mz = batch['mz'].to(device)
            intensity = batch['intensity'].to(device)
            predictions = model(
                mz=mz, intensity=intensity,
                collision_energy=batch['collision_energy'].to(device),
                is_nce=batch['is_nce'].to(device),
                ion_mode=batch['ion_mode'].to(device),
                adduct=batch['adduct_index'].to(device),
                precursor_mask=batch['precursor_mask'].to(device),
                mask=batch.get('peak_mask', None).to(device) if batch.get('peak_mask') is not None else None,
                return_loss=False,
            )
            pred_p = predictions['precursor_atom_counts'].cpu()   # (B, E) float
            tgt_counts = batch['atom_counts']                      # (B, N, E)
            pmask = batch['precursor_mask']                        # (B, N)
            p_idx = pmask.long().argmax(dim=1)
            has_p = pmask.any(dim=1)

            B = mz.shape[0]
            for i in range(B):
                if not has_p[i]:
                    continue
                tgt_p = tgt_counts[i, p_idx[i]]                    # (E,)
                if tgt_p.sum() <= 0:
                    continue
                out['pred_raw'].append(pred_p[i].numpy())
                out['target'].append(tgt_p.numpy())
                out['precursor_mz'].append(float(batch['precursor_mz'][i]))
                meta['adduct'].append(batch['adduct'][i] if batch.get('adduct') else '')
                sids = batch.get('spectrum_ids')
                meta['spectrum_id'].append(int(sids[i]) if sids else -1)
                meta['formula'].append(batch['formula'][i] if batch.get('formula') else '')

    pred_raw = torch.tensor(np.stack(out['pred_raw']), dtype=torch.float32)
    target = torch.tensor(np.stack(out['target']), dtype=torch.float32)
    pmz = torch.tensor(out['precursor_mz'], dtype=torch.float32)
    n = len(meta['adduct'])
    print(f"  valid samples with precursor: {n}")

    # Neutral masses from adduct corrections (same as MetricsCollector)
    neutral = torch.zeros(n)
    known = torch.zeros(n, dtype=torch.bool)
    for i, ad in enumerate(meta['adduct']):
        corr = spectra_adduct_mass_correction(ad)
        if pmz[i] > 0 and ad:
            neutral[i] = pmz[i] - corr
            known[i] = True

    # Same correction params as MetricsCollector defaults
    max_delta = [2 if e in ('C', 'O', 'N') else (0 if e == 'H' else 1) for e in element_names]
    corrected = torch.full_like(pred_raw, float('nan'))
    if known.any():
        corrected[known] = correct_formula(
            pred_raw[known], neutral[known], atom_masses, element_names,
            strategy='full', tie_break='l1', max_delta=max_delta,
            mass_tol=20.0, max_h_adjust=10, max_total_change=4,
        ).float()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        pred_raw=pred_raw.numpy(),
        pred_corrected=corrected.numpy(),
        target=target.numpy(),
        precursor_mz=pmz.numpy(),
        neutral_mass=neutral.numpy(),
        known_mask=known.numpy(),
        adduct=np.array(meta['adduct']),
        spectrum_id=np.array(meta['spectrum_id']),
        formula=np.array(meta['formula']),
        element_names=np.array(element_names),
    )
    print(f"Saved: {args.output}")

    # Quick sanity: corrected EM
    corr_r = torch.round(corrected[known])
    tgt_r = torch.round(target[known])
    active = (tgt_r > 0) | (corr_r > 0)
    exact = (((corr_r - tgt_r).abs() == 0) | ~active).all(dim=1)
    print(f"  sanity corrected EM: {exact.float().mean().item():.4f} (n={known.sum().item()})")


if __name__ == '__main__':
    main()
