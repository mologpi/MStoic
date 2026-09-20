"""
Standalone Model Evaluation Script
==================================

Evaluate a trained checkpoint on the test set with detailed metrics.

Usage:
    python scripts/tests/evaluate_model.py \
        --checkpoint outputs/checkpoints/checkpoint_epoch_50.pt \
        --db data/database/spectraverse-with-anchor.db \
        --config data/configs/dataset_config.json \
        --batch-size 32
"""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import sys
sys.path.insert(0, '.')

from src.data.spectrum_dataset import SpectrumDataset
from src.models import MSEncoderWrapper
from src.evaluation.metrics import MetricsCollector, print_metrics
from src.training.anchor_utils import prepare_anchor_batch





def run_evaluation(
    model, dataloader, device,
    element_names=None,
    atom_masses=None,
    anchor_raw_data=None,
    use_anchor_conditioning=False,
    fp_output_type='count',
    composition_counts=None,
    edge_composition_threshold=None
):
    """Run full evaluation and return metrics.

    Args:
        element_names: List of element symbols for per-element formula accuracy.
        atom_masses: Float tensor of shape (num_elements,). Enables mass-corrected
            formula evaluation if provided.
        anchor_raw_data: Dict of tensors from prepare_anchor_batch().
            If provided and use_anchor_conditioning=True, anchor encodings
            are computed fresh (matching training behavior).
        use_anchor_conditioning: Whether the model was trained with anchors.
    """
    model.eval()
    collector = MetricsCollector(
        element_names=element_names,
        atom_masses=atom_masses,
        fp_output_type=fp_output_type,
        composition_counts=composition_counts,
        edge_composition_threshold=edge_composition_threshold,
    )

    with torch.no_grad():
        # Pre-compute anchor encodings once (they don't change per batch during eval)
        anchor_encodings = None
        if use_anchor_conditioning and anchor_raw_data is not None:
            anchor_encodings = model.encode_anchors(**anchor_raw_data)
            print(f"  Anchor encodings computed: {anchor_encodings.shape}")

        for batch_idx, batch in enumerate(dataloader):
            if (batch_idx + 1) % 100 == 0:
                print(f"  Evaluated {batch_idx + 1}/{len(dataloader)} batches...")

            mz = batch['mz'].to(device)
            intensity = batch['intensity'].to(device)
            collision_energy = batch['collision_energy'].to(device)
            is_nce = batch['is_nce'].to(device)
            ion_mode = batch['ion_mode'].to(device)
            adduct_index = batch['adduct_index'].to(device)
            precursor_mask = batch['precursor_mask'].to(device)
            peak_mask = batch.get('peak_mask', None)
            if peak_mask is not None:
                peak_mask = peak_mask.to(device)

            def _to_device(x):
                return x.to(device) if x is not None else None

            targets = {
                'fingerprint': _to_device(batch.get('fingerprint')),
                'atom_counts': _to_device(batch.get('atom_counts')),
                'adduct_targets': _to_device(batch.get('adduct_targets')),
                'parent_targets': _to_device(batch.get('parent_targets')),
                'precursor_adduct_targets': batch['adduct_index'].to(device),
                'adduct_known_mask': batch['adduct_known_mask'].to(device),
                'fragment_tree_valid_mask': batch['has_fragment_tree'].to(device),
                'explained_peak_mask': _to_device(batch.get('explained_peak_mask')),
                'theoretical_mz': _to_device(batch.get('theoretical_mz')),
            }

            predictions = model(
                mz=mz, intensity=intensity,
                collision_energy=collision_energy, is_nce=is_nce,
                ion_mode=ion_mode,
                adduct=adduct_index, precursor_mask=precursor_mask,
                anchor_encodings=anchor_encodings,
                mask=peak_mask,
                return_loss=True,
                precursor_mz=batch['precursor_mz'].to(device),
                **targets,
            )

            losses = predictions.get('losses', {})
            collector.update(predictions, batch, losses)

    metrics = collector.finalize()
    histogram = collector.get_histogram()
    return metrics, histogram


def main():
    parser = argparse.ArgumentParser(description='Evaluate trained MS encoder model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint .pt file')
    parser.add_argument('--db', type=str, default='data/database/spectraverse-with-anchor.db')
    parser.add_argument('--config', type=str, default='data/configs/dataset_config.json')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--max-peaks', type=int, default=128)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--workers', type=int, default=0,
                        help='DataLoader num_workers. Default 0 because get_collate_fn '
                             'returns a closure which is not picklable on Windows.')
    # Cache directories (must match training script for cache hits)
    parser.add_argument('--fragment-cache', type=str,
                        default='data/processed/fragment-tree-cache')
    parser.add_argument('--fingerprint-cache', type=str,
                        default='data/processed/triple-fingerprint/spectraverse')
    parser.add_argument('--molecular-encoding-cache', type=str, default=None,
                        help='Path to molecular encoding cache (e.g. CDDD). '
                             'If set, overrides --fingerprint-cache.')
    parser.add_argument('--fp-output-type', type=str, default=None,
                        choices=['count', 'binary', 'continuous'],
                        help='Fingerprint/target output type. Overrides config if set.')
    # Model selection (must match the model class used during training)
    parser.add_argument('--simple-model', action='store_true', default=False,
                        help='Use simplified model without anchor conditioning. '
                             'Auto-detected from checkpoint args if available.')
    # Training param overrides (CLI takes precedence over checkpoint)
    parser.add_argument('--lambda-fp', type=float, default=None)
    parser.add_argument('--lambda-atom', type=float, default=None)
    parser.add_argument('--lambda-adduct', type=float, default=None)
    parser.add_argument('--lambda-parent', type=float, default=None)
    parser.add_argument('--lambda-mass', type=float, default=None)
    parser.add_argument('--lambda-precursor-atom', type=float, default=None)
    parser.add_argument('--lambda-precursor-mass', type=float, default=None,
                        help='Weight for precursor-level mass consistency loss (E18). '
                             'Overrides checkpoint value.')
    parser.add_argument('--parent-loss-gamma', type=float, default=None,
                        help='Focal loss gamma for parent relation. Overrides checkpoint value.')

    # Query transformer options (must match training args for query-transformer checkpoints)
    parser.add_argument('--use-query-transformer', action='store_true', default=None,
                        help='Use query transformer read-out (auto-detected from checkpoint if not set)')
    parser.add_argument('--num-query-transformer-layers', type=int, default=None)
    parser.add_argument('--num-element-queries', type=int, default=None)
    parser.add_argument('--num-cddd-queries', type=int, default=None)
    parser.add_argument('--query-attention-heads', type=int, default=None)
    parser.add_argument('--use-adduct-conditioning', action='store_true', default=None,
                        help='Feed adduct embedding and mass correction into the precursor formula head (E19). '
                             'Auto-detected from checkpoint if not set.')
    parser.add_argument('--adduct-emb-dim', type=int, default=None,
                        help='Adduct embedding dimension for formula head conditioning')
    parser.add_argument('--enable-adduct-transform', action='store_true', default=False,
                        help='Map untrained adduct forms (e.g. [M+2H]2+, [2M+H]+) to trained '
                             'ones by transforming precursor m/z. Useful for evaluating '
                             'whether existing models can cover unusual adduct forms '
                             'without retraining.')
    parser.add_argument('--output-metrics', type=str, default=None,
                        help='Optional JSON file to write the full metrics dictionary.')

    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Device: {device}")

    # Load config
    with open(args.config, 'r', encoding='utf-8') as f:
        config = json.load(f)

    # Resolve cache directory
    cache_dir = args.molecular_encoding_cache or args.fingerprint_cache

    # Build test dataset
    print("Building test dataset...")
    test_dataset = SpectrumDataset(
        db_path=args.db,
        config_path=args.config,
        split='test',
        max_peaks=args.max_peaks,
        fragment_cache_dir=args.fragment_cache if args.fragment_cache else None,
        use_fragment_cache=True,
        fingerprint_cache_dir=cache_dir if cache_dir else None,
        enable_adduct_transform=args.enable_adduct_transform,
    )
    if args.enable_adduct_transform:
        print("  Adduct transform enabled: untrained adduct forms will be mapped to trained ones.")

    # Probe fp_dim and fp_output_type from dataset (cache-aware)
    fp_dim = getattr(test_dataset, 'fp_dim', config['fingerprints']['dimension'])
    fp_output_type = args.fp_output_type or getattr(test_dataset, 'fp_output_type', 'count')
    print(f"  Detected fp_dim={fp_dim}, fp_output_type={fp_output_type}")
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=test_dataset.get_collate_fn(),
        num_workers=args.workers,
    )
    print(f"Test dataset size: {len(test_dataset)}")

    # Load model
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location='cpu')

    # Read model architecture from checkpoint args (fallback to defaults)
    ckpt_args = checkpoint.get('args', {})

    # Auto-detect simple model from checkpoint if user didn't specify
    is_simple_model = args.simple_model or ckpt_args.get('simple_model', False)
    use_anchor = ckpt_args.get('use_anchor_conditioning', False)

    if is_simple_model:
        print("Using MSEncoderSimple (no anchor conditioning)")
        from src.models import MSEncoderSimple
        model = MSEncoderSimple(
            hidden_dim=ckpt_args.get('hidden_dim', 256),
            num_transformer_layers=ckpt_args.get('num_layers', 4),
            num_heads=ckpt_args.get('num_heads', 8),
            num_soft_bins=ckpt_args.get('num_soft_bins', 256),
            fp_dim=fp_dim,
            fp_output_type=fp_output_type,
            dropout=ckpt_args.get('dropout', 0.1),
        )
    else:
        print(f"Using MSEncoderWrapper (use_anchor_conditioning={use_anchor})")
        model = MSEncoderWrapper(
            hidden_dim=ckpt_args.get('hidden_dim', 256),
            num_transformer_layers=ckpt_args.get('num_layers', 4),
            num_heads=ckpt_args.get('num_heads', 8),
            num_soft_bins=ckpt_args.get('num_soft_bins', 256),
            num_fourier_freqs=ckpt_args.get('num_fourier_freqs', 16),
            use_anchor_conditioning=use_anchor,
            num_anchors=512,
            num_aggregated=4,
            fp_dim=fp_dim,
            fp_output_type=fp_output_type,
            num_spectra_adducts=len(config['adducts']['from_spectra_table']),
            num_ft_adducts=config['adducts']['num_adducts_from_fragment_tree'],
            num_atom_types=len(config['formulas']['atom_types']),
            atom_types=config['formulas']['atom_types'],
            ft_adduct_list=config['adducts']['from_fragment_tree'],
            spectra_adduct_list=config['adducts']['from_spectra_table'],
            atom_masses=config['formulas']['atom_masses'],
            # Prefer fragment-level weights if available; fallback to molecule-level
            element_loss_weights_zero=config['formulas'].get('fragment_element_loss_weights_zero',
                                                              config['formulas'].get('element_loss_weights_zero', None)),
            element_loss_weights_nonzero=config['formulas'].get('fragment_element_loss_weights_nonzero',
                                                                  config['formulas'].get('element_loss_weights_nonzero', None)),
            parent_loss_gamma=(
                args.parent_loss_gamma
                if args.parent_loss_gamma is not None
                else ckpt_args.get('parent_loss_gamma', 2.0)
            ),
            use_query_transformer=(
                args.use_query_transformer
                if args.use_query_transformer is not None
                else ckpt_args.get('use_query_transformer', False)
            ),
            num_query_transformer_layers=(
                args.num_query_transformer_layers
                if args.num_query_transformer_layers is not None
                else ckpt_args.get('num_query_transformer_layers', 1)
            ),
            num_element_queries=(
                args.num_element_queries
                if args.num_element_queries is not None
                else ckpt_args.get('num_element_queries', None)
            ),
            num_cddd_queries=(
                args.num_cddd_queries
                if args.num_cddd_queries is not None
                else ckpt_args.get('num_cddd_queries', 8)
            ),
            query_attention_heads=(
                args.query_attention_heads
                if args.query_attention_heads is not None
                else ckpt_args.get('query_attention_heads', None)
            ),
            use_adduct_conditioning=(
                args.use_adduct_conditioning
                if args.use_adduct_conditioning is not None
                else ckpt_args.get('use_adduct_conditioning', False)
            ),
            adduct_emb_dim=(
                args.adduct_emb_dim
                if args.adduct_emb_dim is not None
                else ckpt_args.get('adduct_emb_dim', 32)
            ),
            lambda_fp=(
                args.lambda_fp
                if args.lambda_fp is not None
                else ckpt_args.get('lambda_fp', 1.0)
            ),
            lambda_atom=(
                args.lambda_atom
                if args.lambda_atom is not None
                else ckpt_args.get('lambda_atom', 1.0)
            ),
            lambda_adduct=(
                args.lambda_adduct
                if args.lambda_adduct is not None
                else ckpt_args.get('lambda_adduct', 1.0)
            ),
            lambda_parent=(
                args.lambda_parent
                if args.lambda_parent is not None
                else ckpt_args.get('lambda_parent', 1.0)
            ),
            lambda_mass=(
                args.lambda_mass
                if args.lambda_mass is not None
                else ckpt_args.get('lambda_mass', 0.1)
            ),
            lambda_precursor_atom=(
                args.lambda_precursor_atom
                if args.lambda_precursor_atom is not None
                else ckpt_args.get('lambda_precursor_atom', 2.0)
            ),
            lambda_precursor_mass=(
                args.lambda_precursor_mass
                if args.lambda_precursor_mass is not None
                else ckpt_args.get('lambda_precursor_mass', 0.0)
            ),
            rare_elements=config['formulas'].get('rare_elements'),
            rare_element_bins=config['formulas'].get('rare_element_bins'),
            rare_element_class_weights=config['formulas'].get('rare_element_class_weights'),
            rare_element_class_to_count=config['formulas'].get('rare_element_class_to_count'),
            lambda_rare_count=ckpt_args.get('lambda_rare_count', 1.0),
        )

    # Load state dict with strictness handling for simple/model transitions
    missing, unexpected = model.load_state_dict(
        checkpoint['model_state_dict'], strict=False
    )
    if missing:
        print(f"[WARN] Missing keys in checkpoint: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    if unexpected:
        print(f"[WARN] Unexpected keys in checkpoint: {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")

    model = model.to(device)
    model.eval()

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    # Prepare anchor raw data if model was trained with anchor conditioning
    anchor_raw_data = None
    if use_anchor and not is_simple_model:
        if prepare_anchor_batch is None:
            print("[WARN] Cannot prepare anchor batch (prepare_anchor_batch not available). "
                  "Falling back to ZeroCondition.")
        else:
            print("Loading anchor spectra...")
            anchors = test_dataset.get_anchor_spectra()
            if anchors:
                config_adducts = test_dataset.config.get('adducts', {}).get('from_spectra_table', [])
                anchor_raw_data = prepare_anchor_batch(
                    anchors, config_adducts, args.max_peaks, device
                )
                print(f"  {len(anchors)} anchors prepared")
            else:
                print("[WARN] No anchor spectra found. Falling back to ZeroCondition.")

    # Run evaluation
    print("\nRunning evaluation...")
    start = time.time()
    element_names = config.get('formulas', {}).get('atom_types', None)
    metrics, histogram = run_evaluation(
        model, test_loader, device,
        element_names=element_names,
        atom_masses=torch.tensor(config.get('formulas', {}).get('atom_masses', []), dtype=torch.float32),
        anchor_raw_data=anchor_raw_data,
        use_anchor_conditioning=use_anchor,
        fp_output_type=fp_output_type,
        composition_counts=config.get('formulas', {}).get('composition_counts'),
        edge_composition_threshold=args.edge_composition_threshold if hasattr(args, 'edge_composition_threshold') else 1.0,
    )
    elapsed = time.time() - start
    print(f"Evaluation completed in {elapsed:.1f}s")

    # Diagnostic: warn if no fingerprint data was found
    if 'fp/samples' not in metrics or metrics.get('fp/samples', 0) == 0:
        print("\n[WARN] No fingerprint metrics collected.")
        print("       This usually means fingerprint cache files are missing")
        print("       or inaccessible. Expected cache dir:")
        print(f"       {test_dataset.fingerprint_cache_dir if hasattr(test_dataset, 'fingerprint_cache_dir') else 'N/A'}")

    # Print results
    print_metrics(metrics, histogram, config)

    # Optional JSON dump
    if args.output_metrics:
        out_path = Path(args.output_metrics)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"Metrics written to: {out_path}")


if __name__ == '__main__':
    main()
