"""
Training Script for MS Encoder
===============================

Supports multi-GPU training (DistributedDataParallel) and CPU-only mode.

Usage:
    # Single GPU or CPU
    python scripts/training/train.py \
        --db data/database/spectraverse-with-anchor.db \
        --config data/configs/dataset_config.json \
        --epochs 50 \
        --batch-size 32 \
        --lr 1e-4

    # Multi-GPU (on a server with multiple GPUs)
    python -m torch.distributed.launch --nproc_per_node=2 scripts/training/train.py \
        --db data/database/spectraverse-with-anchor.db \
        --config data/configs/dataset_config.json \
        --epochs 50 \
        --batch-size 64

    # Resume from checkpoint
    python scripts/training/train.py \
        --db data/database/spectraverse-with-anchor.db \
        --config data/configs/dataset_config.json \
        --resume outputs/checkpoints/checkpoint_epoch_10.pt
"""

import argparse
import json
import os
import random
import sqlite3
import time
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional, Set

import numpy as np

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

from src.data.spectrum_dataset import SpectrumDataset
from src.models import MSEncoderWrapper, MSEncoderSimple

# Import shared utilities (extracted from scripts/ to src/ in Batch D)
from src.evaluation.metrics import MetricsCollector, print_metrics
from src.training.checkpoint import save_checkpoint, load_checkpoint
from src.training.anchor_utils import prepare_anchor_batch


def parse_args():
    parser = argparse.ArgumentParser(description="Train MS Encoder")

    # Data
    parser.add_argument('--db', type=str, default='data/database/spectraverse-with-anchor.db')
    parser.add_argument('--config', type=str, default='data/configs/dataset_config.json')
    parser.add_argument('--split', type=str, default='train',
                        help='Split to train on (only train supported)')
    parser.add_argument('--max-peaks', type=int, default=100)
    parser.add_argument('--fragment-cache', type=str,
                        default='data/processed/fragment-tree-cache')
    parser.add_argument('--fingerprint-cache', type=str,
                        default='data/processed/triple-fingerprint/spectraverse')
    parser.add_argument('--molecular-encoding-cache', type=str, default=None,
                        help='Path to molecular encoding cache (e.g. CDDD). '
                             'If set, overrides --fingerprint-cache.')
    parser.add_argument('--mz-jitter-ppm', type=float, default=0.0,
                        help='m/z jitter in ppm (uniform ±ppm). Only applied to training split.')
    parser.add_argument('--intensity-noise-ratio', type=float, default=0.0,
                        help='Intensity multiplicative noise ratio (uniform ±ratio). '
                             'Applied before base-peak normalization, training split only.')
    parser.add_argument('--peak-dropout-prob', type=float, default=0.0,
                        help='Per-peak dropout probability (uniform). '
                             'Use --peak-dropout-segments for adaptive dropout.')
    parser.add_argument('--peak-dropout-segments', type=str, default=None,
                        help='Adaptive peak dropout by spectrum peak count, '
                             'e.g. "20:0.4,50:0.1" means: <=20 peaks->0.4, '
                             '21-50->0.1, >50->0.0. Overrides --peak-dropout-prob '
                             'when set.')
    parser.add_argument('--edge-composition-threshold', type=float, default=0.0,
                        help='Compositions with less than this %% of training data '
                             'are treated as edge and get multiplied peak dropout. '
                             '(e.g. 0.5 = 0.5%%). Requires composition_counts in config.')
    parser.add_argument('--edge-peak-dropout-multiplier', type=float, default=1.0,
                        help='Multiply peak dropout prob by this for edge compositions. '
                             '(e.g. 3.0 means edge gets 3x higher dropout).')

    # Model
    parser.add_argument('--head-dropout', type=float, default=None,
                        help='Dropout probability for formula prediction heads '
                             '(PrecursorFormulaHead, RareElementCountHead). '
                             'If not set, uses the same value as --dropout.')
    parser.add_argument('--hidden-dim', type=int, default=256)
    parser.add_argument('--num-layers', type=int, default=4,
                        help='Number of transformer layers')
    parser.add_argument('--num-heads', type=int, default=8)
    parser.add_argument('--num-soft-bins', type=int, default=256)
    parser.add_argument('--num-fourier-freqs', type=int, default=16)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--use-anchor-conditioning', action='store_true', default=False,
                        help='Enable anchor conditioning (uses more memory)')
    parser.add_argument('--simple-model', action='store_true', default=False,
                        help='Use simplified model without anchor conditioning')

    # Query transformer options
    parser.add_argument('--use-query-transformer', action='store_true', default=False,
                        help='Use query transformer for formula/CDDD read-out instead of CLS')
    parser.add_argument('--num-query-transformer-layers', type=int, default=1,
                        help='Number of cross-attention layers in the query transformer')
    parser.add_argument('--num-element-queries', type=int, default=None,
                        help='Number of element queries (default: num_atom_types)')
    parser.add_argument('--num-cddd-queries', type=int, default=8,
                        help='Number of CDDD queries (target split into this many chunks)')
    parser.add_argument('--query-attention-heads', type=int, default=None,
                        help='Number of attention heads in query transformer (default: --num-heads)')
    parser.add_argument('--use-adduct-conditioning', action='store_true', default=False,
                        help='Feed adduct embedding and mass correction into the precursor formula head (E19)')
    parser.add_argument('--adduct-emb-dim', type=int, default=32,
                        help='Adduct embedding dimension for formula head conditioning')

    # Training
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-5)
    parser.add_argument('--grad-clip', type=float, default=1.0,
                        help='Gradient clipping norm')
    parser.add_argument('--warmup-epochs', type=int, default=2,
                        help='Learning rate warmup epochs')
    parser.add_argument('--adduct-mask-prob', type=float, default=0.0,
                        help='Probability of masking adduct input as Unknown (input perturbation)')
    parser.add_argument('--ce-mask-prob', type=float, default=0.0,
                        help='Probability of masking collision energy input as unknown (-1.0 sentinel, input perturbation)')
    parser.add_argument('--anchor-drop-prob', type=float, default=0.0,
                        help='Probability of dropping anchor conditioning for unconditional training')
    parser.add_argument('--anchor-grad-ratio', type=float, default=0.05,
                        help='Fraction of anchors to compute gradients for per batch (0.05 = 5%% of 512 = 26)')

    # Loss weights
    parser.add_argument('--lambda-fp', type=float, default=1.0)
    parser.add_argument('--lambda-atom', type=float, default=1.0)
    parser.add_argument('--lambda-adduct', type=float, default=1.0)
    parser.add_argument('--lambda-parent', type=float, default=1.0)
    parser.add_argument('--lambda-mass', type=float, default=0.1)
    parser.add_argument('--lambda-precursor-atom', type=float, default=2.0,
                        help='Weight for precursor formula prediction (global CLS head). '
                             'Higher than lambda_atom because this head has 100% supervision.')
    parser.add_argument('--lambda-precursor-mass', type=float, default=0.0,
                        help='Weight for precursor-level mass consistency loss (E18). '
                             'Uses straight-through rounding to avoid fractional atom counts.')
    parser.add_argument('--lambda-rare-count', type=float, default=1.0,
                        help='Weight for rare element count classification loss (E21).')
    parser.add_argument('--parent-loss-gamma', type=float, default=2.0,
                        help='Focal loss gamma for parent relation. 0.0 = standard BCE.')
    parser.add_argument('--fp-output-type', type=str, default=None,
                        choices=['count', 'binary', 'continuous'],
                        help='Fingerprint/target output type. '
                             'Defaults to config["fingerprints"]["output_type"] if available, else "count".')

    # Multi-GPU
    parser.add_argument('--world-size', type=int, default=1,
                        help='Number of processes for distributed training')
    parser.add_argument('--rank', type=int, default=0,
                        help='Rank for distributed training')
    parser.add_argument('--local-rank', type=int, default=-1,
                        help='Local rank for distributed training (torchrun sets this)')

    # Checkpointing
    parser.add_argument('--output-dir', type=str, default='outputs')
    parser.add_argument('--checkpoint-dir', type=str, default=None,
                        help='Override output dir for checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--override-lr', type=float, default=None,
                        help='Override learning rate when resuming (e.g., --override-lr 5e-5)')
    parser.add_argument('--override-epochs', type=int, default=None,
                        help='Override total epochs when resuming (e.g., --override-epochs 15)')
    parser.add_argument('--reset-optimizer', action='store_true', default=False,
                        help='Reset optimizer state when resuming (use new LR, drop momentum buffers)')
    parser.add_argument('--save-every', type=int, default=5,
                        help='Save checkpoint every N epochs')

    # Logging
    parser.add_argument('--log-every', type=int, default=100,
                        help='Log every N batches')
    parser.add_argument('--tensorboard', action='store_true', default=True,
                        help='Use TensorBoard logging')

    # Evaluation
    parser.add_argument('--test', action='store_true', default=False,
                        help='Run full evaluation on test set and exit (requires --resume)')
    parser.add_argument('--test-output-metrics', type=str, default=None,
                        help='If --test, write the full metrics dictionary to this JSON file.')
    parser.add_argument('--eval-every', type=int, default=5,
                        help='Run fast validation (loss only) every N epochs')
    parser.add_argument('--best-metric', type=str, default='val_loss',
                        help='Metric to track for best model selection. Examples: '
                             'val_loss, precursor_formula/exact_match, '
                             'precursor_formula_corrected/exact_match, fp/hamming_mean')
    parser.add_argument('--best-metric-mode', type=str, default='auto',
                        choices=['min', 'max', 'auto'],
                        help='Whether lower (min) or higher (max) is better. '
                             'auto = infer from metric name (default).')

    # Misc
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num-workers', type=int, default=4,
                        help='DataLoader num_workers')
    parser.add_argument('--pin-memory', action='store_true', default=True,
                        help='Pin memory for DataLoader')
    parser.add_argument('--max-samples', type=int, default=None,
                        help='Limit training dataset to N samples (for quick smoke tests)')

    args = parser.parse_args()
    # Save argparse defaults so merge_args_with_checkpoint can distinguish
    # "user explicitly provided a value" from "value came from argparse default".
    args._argparse_defaults = {
        action.dest: action.default
        for action in parser._actions
        if hasattr(action, 'default') and action.dest != 'help'
    }
    return args


def setup_distributed(args):
    """Setup distributed training if available."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        args.rank = int(os.environ['RANK'])
        args.world_size = int(os.environ['WORLD_SIZE'])
        args.local_rank = int(os.environ['LOCAL_RANK'])
    elif args.local_rank >= 0:
        # torchrun sets local_rank
        pass
    else:
        # Single process
        args.rank = 0
        args.world_size = 1
        args.local_rank = -1

    if args.world_size > 1:
        if args.local_rank >= 0:
            torch.cuda.set_device(args.local_rank)
            dist.init_process_group(backend='nccl' if torch.cuda.is_available() else 'gloo')
        else:
            dist.init_process_group(backend='gloo')
    elif torch.cuda.is_available():
        # Single GPU but not using distributed
        torch.cuda.set_device(0)

    return args.rank == 0


def cleanup_distributed():
    """Cleanup distributed training."""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Architecture parameters that must match checkpoint (shape-dependent).
# These are restored from checkpoint; CLI values are ignored with a warning.
ARCHITECTURE_KEYS = {
    'hidden_dim', 'num_layers', 'num_heads', 'num_soft_bins', 'num_fourier_freqs',
    'use_anchor_conditioning', 'simple_model', 'fp_dim',
    # Query transformer architecture must be preserved on resume
    'use_query_transformer', 'num_query_transformer_layers', 'num_element_queries',
    'num_cddd_queries', 'query_attention_heads',
    # Adduct conditioning architecture must be preserved on resume
    'use_adduct_conditioning', 'adduct_emb_dim',
}

# Training parameters that CLI should override on resume.
# Allows tuning loss weights, gamma, dropout, etc. without restarting from scratch.
TRAINING_KEYS = {
    'lambda_fp', 'lambda_atom', 'lambda_adduct', 'lambda_parent', 'lambda_mass',
    'lambda_precursor_atom', 'lambda_precursor_mass', 'parent_loss_gamma', 'dropout', 'grad_clip',
    'adduct_mask_prob', 'ce_mask_prob', 'anchor_drop_prob', 'anchor_grad_ratio',
    'weight_decay', 'fp_output_type',
}


def _is_explicit_override(args, key):
    """Return True if the user explicitly provided ``key`` on the CLI.

    Distinguishes argparse defaults from user-supplied values by comparing
    against ``args._argparse_defaults`` (populated in ``parse_args()``).
    """
    defaults = getattr(args, '_argparse_defaults', {})
    if key not in defaults:
        return True  # no default known → treat as explicit to be safe
    cli_val = getattr(args, key, None)
    return cli_val != defaults[key]


def merge_args_with_checkpoint(args, ckpt_args, is_master=True):
    """Merge CLI args with checkpoint args.

    Architecture params: must match checkpoint (checkpoint wins, warn if CLI differs)
    Training params: CLI takes precedence *only* when explicitly provided
    Data params (element_loss_weights, atom_masses): handled in get_model_config
        from current config, independent of checkpoint.

    Returns:
        Merged argparse.Namespace. Original ``args`` is not modified.
    """
    if not ckpt_args:
        return args

    merged = argparse.Namespace(**vars(args))
    any_arch_mismatch = False

    # Architecture params: checkpoint wins (must match for shape compatibility)
    for key in sorted(ARCHITECTURE_KEYS):
        ckpt_val = ckpt_args.get(key)
        cli_val = getattr(args, key, None)
        if ckpt_val is not None and cli_val is not None:
            if ckpt_val != cli_val:
                if is_master:
                    print(
                        f"  [WARN] Architecture param '{key}' mismatch: "
                        f"CLI={cli_val}, checkpoint={ckpt_val}. "
                        f"Using checkpoint value to avoid shape mismatch."
                    )
                setattr(merged, key, ckpt_val)
                any_arch_mismatch = True
        elif ckpt_val is not None:
            # CLI doesn't have this param (unlikely but possible if arg was removed)
            setattr(merged, key, ckpt_val)

    if any_arch_mismatch and is_master:
        print("  [INFO] Architecture parameters restored from checkpoint. Model shapes preserved.")

    # Training params: CLI takes precedence only when explicitly provided.
    # This prevents argparse defaults from silently reverting checkpoint values.
    for key in sorted(TRAINING_KEYS):
        cli_val = getattr(args, key, None)
        ckpt_val = ckpt_args.get(key)
        if cli_val is not None and ckpt_val is not None:
            if cli_val != ckpt_val:
                if _is_explicit_override(args, key):
                    if is_master:
                        print(
                            f"  [INFO] Training param '{key}' override: "
                            f"checkpoint={ckpt_val} -> CLI={cli_val}"
                        )
                    # CLI wins
                else:
                    # CLI value matches argparse default → user did not specify
                    if is_master:
                        print(
                            f"  [INFO] Training param '{key}' using checkpoint value "
                            f"{ckpt_val} (CLI matches default)"
                        )
                    setattr(merged, key, ckpt_val)
            # else same value, nothing to do
        elif ckpt_val is not None and cli_val is None:
            # CLI doesn't have this param, use checkpoint value
            setattr(merged, key, ckpt_val)

    # LR special handling: CLI --lr overrides checkpoint lr only when explicitly provided.
    if hasattr(args, 'lr') and ckpt_args.get('lr') is not None:
        if args.lr != ckpt_args['lr']:
            if _is_explicit_override(args, 'lr'):
                if is_master:
                    print(
                        f"  [INFO] LR override: checkpoint={ckpt_args['lr']} -> CLI={args.lr}"
                    )
                merged._lr_override = args.lr
            else:
                # CLI lr matches argparse default → user did not specify
                if is_master:
                    print(
                        f"  [INFO] LR using checkpoint value {ckpt_args['lr']} "
                        f"(CLI matches default)"
                    )
                merged._lr_override = None
                setattr(merged, 'lr', ckpt_args['lr'])
        else:
            merged._lr_override = None
    else:
        merged._lr_override = None

    # weight_decay special handling: similar to LR, must be re-applied after
    # load_checkpoint() restores optimizer state dict (which overwrites param_groups).
    if hasattr(args, 'weight_decay') and ckpt_args.get('weight_decay') is not None:
        if args.weight_decay != ckpt_args['weight_decay']:
            if _is_explicit_override(args, 'weight_decay'):
                if is_master:
                    print(
                        f"  [INFO] weight_decay override: checkpoint={ckpt_args['weight_decay']} -> CLI={args.weight_decay}"
                    )
                merged._wd_override = args.weight_decay
            else:
                if is_master:
                    print(
                        f"  [INFO] weight_decay using checkpoint value {ckpt_args['weight_decay']} "
                        f"(CLI matches default)"
                    )
                merged._wd_override = None
                setattr(merged, 'weight_decay', ckpt_args['weight_decay'])
        else:
            merged._wd_override = None
    else:
        merged._wd_override = None

    return merged


def get_model_config(args, config):
    """Extract model config from args and dataset config.

    Note: num_adducts is deprecated. Use num_spectra_adducts (for input
    embedding + precursor prediction) and num_ft_adducts (for child ion
    prediction) separately.
    """
    return {
        'hidden_dim': args.hidden_dim,
        'num_transformer_layers': args.num_layers,
        'num_heads': args.num_heads,
        'num_soft_bins': args.num_soft_bins,
        'num_fourier_freqs': args.num_fourier_freqs,
        'num_ion_modes': 2,
        'num_spectra_adducts': len(config['adducts']['from_spectra_table']),
        'num_ft_adducts': config['adducts']['num_adducts_from_fragment_tree'],
        'dropout': args.dropout,
        'use_anchor_conditioning': args.use_anchor_conditioning,
        'num_anchors': 512,
        'num_aggregated': 4,
        'fp_dim': getattr(args, 'fp_dim', config['fingerprints']['dimension']),
        'fp_output_type': args.fp_output_type or config['fingerprints'].get('output_type', 'count'),
        'num_atom_types': len(config['formulas']['atom_types']),
        'atom_types': config['formulas']['atom_types'],
        'ft_adduct_list': config['adducts']['from_fragment_tree'],
        'spectra_adduct_list': config['adducts']['from_spectra_table'],
        'atom_masses': config['formulas']['atom_masses'],
        # Prefer fragment-level weights if available; fallback to molecule-level
        'element_loss_weights_zero': config['formulas'].get('fragment_element_loss_weights_zero',
                                                            config['formulas'].get('element_loss_weights_zero', None)),
        'element_loss_weights_nonzero': config['formulas'].get('fragment_element_loss_weights_nonzero',
                                                                config['formulas'].get('element_loss_weights_nonzero', None)),
        # NOTE: Element normalization was disabled (v15) because it caused
        # C/H predictions to collapse. The element_std_nz parameter is kept
        # in MultiTaskLoss for optional use, but not passed by default.
        'lambda_fp': args.lambda_fp,
        'lambda_atom': args.lambda_atom,
        'lambda_adduct': args.lambda_adduct,
        'lambda_parent': args.lambda_parent,
        'lambda_mass': args.lambda_mass,
        'lambda_precursor_atom': args.lambda_precursor_atom,
        'lambda_precursor_mass': args.lambda_precursor_mass,
        'parent_loss_gamma': args.parent_loss_gamma,
        # Query transformer options
        'use_query_transformer': args.use_query_transformer,
        'num_query_transformer_layers': args.num_query_transformer_layers,
        'num_element_queries': args.num_element_queries,
        'num_cddd_queries': args.num_cddd_queries,
        'query_attention_heads': args.query_attention_heads,
        # Adduct conditioning (E19)
        'use_adduct_conditioning': args.use_adduct_conditioning,
        'adduct_emb_dim': args.adduct_emb_dim,
        # Head regularization (peak dropout applied in dataset, not model)
        'head_dropout': args.head_dropout,
        # Rare element count classification (E21)
        'rare_elements': config['formulas'].get('rare_elements'),
        'rare_element_bins': config['formulas'].get('rare_element_bins'),
        'rare_element_class_weights': config['formulas'].get('rare_element_class_weights'),
        'rare_element_class_to_count': config['formulas'].get('rare_element_class_to_count'),
        'lambda_rare_count': args.lambda_rare_count,
    }


def build_model(args, config):
    """Build model based on arguments."""
    model_config = get_model_config(args, config)

    if args.simple_model:
        model = MSEncoderSimple(
            hidden_dim=args.hidden_dim,
            num_transformer_layers=args.num_layers,
            num_heads=args.num_heads,
            num_soft_bins=args.num_soft_bins,
            fp_dim=getattr(args, 'fp_dim', config['fingerprints']['dimension']),
            fp_output_type=args.fp_output_type or config['fingerprints'].get('output_type', 'count'),
            dropout=args.dropout,
        )
    else:
        model = MSEncoderWrapper(**model_config)

    return model


def compute_anchor_encodings_with_subset_grad(model, anchor_raw_data, grad_ratio=0.25):
    """
    Compute anchor encodings for all K anchors per batch, but only retain
    gradients for a random subset of S = int(K * grad_ratio) anchors.

    This implements the "global anchors + random subset gradient update"
    strategy from the design doc:
    - All K anchors are encoded fresh each batch (stays in sync with weights)
    - Only S anchors retain gradients (saves memory vs full K)
    - Remaining K-S anchors are detached (forward only)
    - All K anchors are fed to the aggregator for cross-attention

    Args:
        model: MSEncoderWrapper (unwrapped, not DDP)
        anchor_raw_data: dict of tensors from prepare_anchor_batch
        grad_ratio: fraction of anchors to compute gradients for

    Returns:
        anchor_encodings: (K, N, C) where only selected anchors retain grads
    """
    K = anchor_raw_data['mz'].size(0)
    S = max(1, int(K * grad_ratio))

    # Compute all K anchor encodings with gradient graph
    anchor_encodings = model.encode_anchors(**anchor_raw_data)  # (K, N, C)

    if S >= K:
        return anchor_encodings  # All anchors participate in gradients

    # Randomly select S anchors for gradient retention
    selected_indices = torch.randperm(K, device=anchor_encodings.device)[:S]

    # Mixed strategy: selected positions keep grad, others detached
    # Use torch.where instead of in-place assignment in no_grad context
    # to ensure gradients flow correctly to selected anchors
    selected_mask = torch.zeros(K, dtype=torch.bool, device=anchor_encodings.device)
    selected_mask[selected_indices] = True

    anchor_mixed = torch.where(
        selected_mask.view(K, 1, 1),
        anchor_encodings,           # Keep gradients for selected
        anchor_encodings.detach()   # Detach others
    )

    return anchor_mixed


def build_optimizer(model, args):
    """Build optimizer and scheduler."""
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    return optimizer


def build_scheduler(optimizer, args, steps_per_epoch):
    """Build learning rate scheduler with warmup."""
    from torch.optim.lr_scheduler import LambdaLR

    def warmup_lambda(step):
        if step < args.warmup_epochs * steps_per_epoch:
            return float(step) / float(max(1, args.warmup_epochs * steps_per_epoch))
        return 1.0

    scheduler = LambdaLR(optimizer, lr_lambda=warmup_lambda)
    return scheduler


def log_metrics(writer, metrics, step, prefix=''):
    """Log metrics to TensorBoard."""
    if writer is None:
        return

    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            writer.add_scalar(f'{prefix}/{key}' if prefix else key, value, step)


def train_epoch(
    model,
    dataloader,
    optimizer,
    scheduler,
    device,
    args,
    epoch,
    writer=None,
    rank=0,
    anchor_raw_data=None,
    adduct_list=None,
):
    """Train for one epoch."""
    model.train()

    total_loss = 0.0
    num_batches = 0
    epoch_start = time.time()

    # Metrics accumulation
    # Keys must match MultiTaskLoss output keys with 'loss/' prefix
    loss_metrics = {
        'loss/total': 0.0,
        'loss/fp': 0.0,
        'loss/atom': 0.0,
        'loss/precursor_atom': 0.0,
        'loss/precursor_rare': 0.0,
        'loss/adduct': 0.0,
        'loss/child_adduct': 0.0,
        'loss/parent': 0.0,
        'loss/mass': 0.0,
    }
    # Count how many batches actually contributed to each metric.
    # Sparse losses (e.g. parent relation when no fragment tree data)
    # may be absent from some batches; averaging only over valid batches
    # prevents underestimation.
    loss_counts = {k: 0 for k in loss_metrics}

    for batch_idx, batch in enumerate(dataloader):
        batch_start = time.time()

        # Move data to device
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

        # Randomly mask adduct input as Unknown (input perturbation)
        # Only apply during training with non-zero mask probability
        masked_adduct_index = adduct_index.clone()
        if args.adduct_mask_prob > 0 and model.training:
            mask_flag = torch.rand(adduct_index.size(0), device=device) < args.adduct_mask_prob
            if mask_flag.any():
                # 'Unknown' is reserved at index 0 in from_spectra_table.
                # PeaksEncoder already applies ion_mode embedding separately,
                # so no need for +Unknown/-Unknown distinction.
                unknown_adduct_idx = adduct_list.index('Unknown') if adduct_list and 'Unknown' in adduct_list else 0
                masked_adduct_index[mask_flag] = unknown_adduct_idx

        # Randomly mask collision energy as unknown (input perturbation)
        # Uses -1.0 as sentinel value; PeaksEncoder detects negative values
        # and replaces them with the learnable unknown_ce_embed
        masked_collision_energy = collision_energy.clone()
        if args.ce_mask_prob > 0 and model.training:
            ce_mask_flag = torch.rand(collision_energy.size(0), device=device) < args.ce_mask_prob
            if ce_mask_flag.any():
                masked_collision_energy[ce_mask_flag] = -1.0

        # Targets (use original adduct_index, not masked)
        targets = {
            'fingerprint': batch['fingerprint'].to(device),
            'atom_counts': batch['atom_counts'].to(device),
            'adduct_targets': batch['adduct_targets'].to(device),
            'parent_targets': batch['parent_targets'].to(device),
            # Precursor adduct target is the same as adduct_index (class index)
            'precursor_adduct_targets': batch['adduct_index'].to(device),
            # Masks
            'adduct_known_mask': batch['adduct_known_mask'].to(device),
            # Per-spectrum fragment tree validity
            'fragment_tree_valid_mask': batch['has_fragment_tree'].to(device),
            # Per-peak mask: only explained peaks participate in fragment tree losses
            'explained_peak_mask': batch['explained_peak_mask'].to(device),
            # Theoretical m/z from annotated formula+ion (more accurate than measured)
            'theoretical_mz': batch['theoretical_mz'].to(device),
        }

        # Compute anchor encodings fresh each batch (stays in sync with weights)
        # Only a random subset retains gradients to save memory.
        batch_anchor_encodings = None
        if anchor_raw_data is not None and args.use_anchor_conditioning:
            # Check unconditional drop
            use_anchors = True
            if args.anchor_drop_prob > 0 and model.training:
                if torch.rand(1).item() < args.anchor_drop_prob:
                    use_anchors = False

            if use_anchors:
                model_for_anchors = model.module if isinstance(model, DDP) else model
                batch_anchor_encodings = compute_anchor_encodings_with_subset_grad(
                    model_for_anchors,
                    anchor_raw_data,
                    grad_ratio=args.anchor_grad_ratio,
                )
            # else: None -> MSEncoderWrapper uses ZeroCondition

        # Forward pass (use masked inputs for perturbation)
        predictions = model(
            mz=mz,
            intensity=intensity,
            collision_energy=masked_collision_energy,
            is_nce=is_nce,
            ion_mode=ion_mode,
            adduct=masked_adduct_index,
            precursor_mask=precursor_mask,
            anchor_encodings=batch_anchor_encodings,
            mask=peak_mask,
            return_loss=True,
            precursor_mz=batch['precursor_mz'].to(device),
            **targets,
        )

        # Get loss
        losses = predictions.get('losses', {})
        loss = losses.get('total', torch.tensor(0.0, device=device))

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        optimizer.step()
        if scheduler:
            scheduler.step()

        # Accumulate metrics
        total_loss += loss.item()
        num_batches += 1

        for key, value in losses.items():
            metric_key = f'loss/{key}'
            if metric_key in loss_metrics:
                loss_metrics[metric_key] += value.item()
                loss_counts[metric_key] += 1

        # Logging
        if rank == 0 and (batch_idx + 1) % args.log_every == 0:
            avg_loss = total_loss / num_batches
            elapsed = time.time() - epoch_start
            step = epoch * len(dataloader) + batch_idx

            log_msg = (
                f"Epoch [{epoch}/{args.epochs}] "
                f"Batch [{batch_idx + 1}/{len(dataloader)}] "
                f"Loss: {avg_loss:.4f} "
                f"LR: {optimizer.param_groups[0]['lr']:.2e} "
                f"Time: {elapsed:.1f}s"
            )
            print(log_msg)

            # TensorBoard
            if writer:
                writer.add_scalar('train/loss', avg_loss, step)
                writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], step)
                for key, value in losses.items():
                    # losses values are tensors, not Python scalars
                    val = value.item() if isinstance(value, torch.Tensor) else value
                    writer.add_scalar(f'train/{key}', val, step)

    # Average metrics: divide by the number of batches that actually
    # contributed to each loss, not the total batch count. This corrects
    # the bias for sparse losses that are absent in some batches.
    avg_metrics = {
        k: (loss_metrics[k] / max(1, loss_counts[k]))
        for k in loss_metrics
    }
    avg_metrics['epoch_time'] = time.time() - epoch_start

    return avg_metrics


def evaluate(model, dataloader, device, args, is_test=False, anchor_raw_data=None,
             element_names=None, atom_masses=None, fp_output_type='count',
             composition_counts=None, edge_composition_threshold=0.0):
    """Evaluate model with detailed metrics.

    Computes full metrics for every call (fast validation and full test).
    The MetricsCollector overhead is negligible compared to model forward.

    Args:
        is_test: If True, print verbose output and return histogram.
            If False, run silently (fast validation during training).
        anchor_raw_data: Dict of tensors from prepare_anchor_batch().
            Required when use_anchor_conditioning=True to match training
            behavior (real anchors instead of ZeroCondition).
        element_names: List of element symbols for per-element formula accuracy.
        atom_masses: Float tensor of shape (num_elements,). Enables
            mass-corrected formula evaluation if provided.
        composition_counts: Dict of composition→count. Enables per-composition
            metrics and main/edge split.
        edge_composition_threshold: % threshold for edge composition split.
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
        # Pre-compute anchor encodings once (matching training behavior)
        anchor_encodings = None
        if args.use_anchor_conditioning and anchor_raw_data is not None:
            model_for_anchors = model.module if hasattr(model, 'module') else model
            anchor_encodings = model_for_anchors.encode_anchors(**anchor_raw_data)
            if is_test and hasattr(args, 'rank') and args.rank == 0:
                print(f"  Anchor encodings computed: {anchor_encodings.shape}")

        def _to_device(x):
            return x.to(device) if x is not None else None

        for batch in dataloader:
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
    # Ensure val_loss key exists (derived from loss tracking)
    if 'loss/total' in metrics:
        metrics['val_loss'] = metrics['loss/total']

    histogram = collector.get_histogram() if is_test else None
    return metrics, histogram


def main():
    args = parse_args()

    # Setup distributed
    is_master = setup_distributed(args)
    set_seed(args.seed)

    # Device
    if torch.cuda.is_available():
        device = torch.device(f'cuda:{args.local_rank}' if args.local_rank >= 0 else 'cuda:0')
    else:
        device = torch.device('cpu')

    if is_master:
        print(f"Device: {device}")
        print(f"World size: {args.world_size}")
        print(f"Arguments: {args}")

    # Load config
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Config not found: {config_path}")
        return

    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)

    if is_master:
        print(f"Config loaded: {config_path}")
        print(f"  Fingerprint dim: {config['fingerprints']['dimension']}")
        print(f"  Num adducts: {config['adducts']['num_adducts_from_spectra']}")
        print(f"  Num fragment tree adducts: {config['adducts']['num_adducts_from_fragment_tree']}")

    # Build datasets
    if is_master:
        print("Building datasets...")

    cache_dir = args.molecular_encoding_cache or args.fingerprint_cache

    if args.test:
        # Test-only: only need test dataset
        test_dataset = SpectrumDataset(
            db_path=args.db,
            config_path=args.config,
            split='test',
            max_peaks=args.max_peaks,
            fragment_cache_dir=args.fragment_cache if args.fragment_cache else None,
            use_fragment_cache=True,
            fingerprint_cache_dir=cache_dir if cache_dir else None,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=test_dataset.get_collate_fn(),
            pin_memory=args.pin_memory and torch.cuda.is_available(),
        )
        if is_master:
            print(f"Test dataset size: {len(test_dataset)}")
            print(f"Test batches: {len(test_loader)}")
        train_loader = None
    else:
        # Training: need both train and test datasets
        train_dataset = SpectrumDataset(
            db_path=args.db,
            config_path=args.config,
            split='train',
            max_peaks=args.max_peaks,
            fragment_cache_dir=args.fragment_cache if args.fragment_cache else None,
            use_fragment_cache=True,
            fingerprint_cache_dir=cache_dir if cache_dir else None,
            mz_jitter_ppm=args.mz_jitter_ppm,
            intensity_noise_ratio=args.intensity_noise_ratio,
            peak_dropout_prob=args.peak_dropout_prob,
            peak_dropout_segments=args.peak_dropout_segments,
            edge_composition_threshold=args.edge_composition_threshold,
            edge_peak_dropout_multiplier=args.edge_peak_dropout_multiplier,
        )
        test_dataset = SpectrumDataset(
            db_path=args.db,
            config_path=args.config,
            split='test',
            max_peaks=args.max_peaks,
            fragment_cache_dir=args.fragment_cache if args.fragment_cache else None,
            use_fragment_cache=True,
            fingerprint_cache_dir=cache_dir if cache_dir else None,
        )

        # Optional: limit training samples for smoke tests
        train_collate_fn = train_dataset.get_collate_fn()
        if args.max_samples is not None and args.max_samples < len(train_dataset):
            from torch.utils.data import Subset
            indices = list(range(args.max_samples))
            train_dataset = Subset(train_dataset, indices)
            if is_master:
                print(f"  (Limited to {args.max_samples} samples for smoke test)")

        if is_master:
            print(f"Train dataset size: {len(train_dataset)}")
            print(f"Test dataset size: {len(test_dataset)}")

        # Build dataloaders
        # Optional adduct-form-based oversampling: if config contains
        # adducts.oversample_factors, use a WeightedRandomSampler to up-sample
        # rare adduct forms during training.
        def _get_adduct_oversample_weights(ds):
            if hasattr(ds, 'get_adduct_oversample_weights'):
                return ds.get_adduct_oversample_weights()
            # Handle torch.utils.data.Subset
            if hasattr(ds, 'dataset') and hasattr(ds.dataset, 'get_adduct_oversample_weights'):
                all_weights = ds.dataset.get_adduct_oversample_weights()
                return all_weights[ds.indices]
            return None

        def _get_composition_oversample_weights(ds, cfg):
            factors = cfg.get('formulas', {}).get('composition_oversample_factors')
            if not factors:
                return None

            if hasattr(ds, 'spectrum_ids'):
                spec_ids = ds.spectrum_ids
            elif hasattr(ds, 'dataset') and hasattr(ds.dataset, 'spectrum_ids'):
                spec_ids = [ds.dataset.spectrum_ids[i] for i in ds.indices]
            else:
                return None
            db_path = getattr(ds, 'db_path', None)
            if db_path is None:
                return None

            # Query all train formulas
            con = sqlite3.connect(str(db_path))
            cur = con.cursor()
            cur.execute("""
                SELECT s.id, m.formula
                FROM spectra s
                JOIN molecules m ON s.molecule_id = m.id
                WHERE s.is_test = 0
                  AND s.ms_level = 2
                  AND m.formula IS NOT NULL
                  AND m.formula != ''
            """)
            id_to_formula = {sid: (formula or '') for sid, formula in cur.fetchall()}
            con.close()

            weights = np.ones(len(spec_ids), dtype=np.float32)
            for i, sid in enumerate(spec_ids):
                formula = id_to_formula.get(sid, '')
                if formula:
                    elems = sorted(set(re.findall(r'[A-Z][a-z]*', formula)))
                    composition_key = ''.join(elems)
                    weights[i] = factors.get(composition_key, 1.0)
            return weights

        adduct_weights = _get_adduct_oversample_weights(train_dataset)
        composition_weights = _get_composition_oversample_weights(train_dataset, config)
        if adduct_weights is not None and composition_weights is not None:
            train_weights = adduct_weights * composition_weights
        elif adduct_weights is not None:
            train_weights = adduct_weights
        elif composition_weights is not None:
            train_weights = composition_weights
        else:
            train_weights = None
        use_oversampling = (
            train_weights is not None
            and train_weights.max() > 1.0 + 1e-6
        )

        train_sampler = None
        if use_oversampling:
            # Normalize weights to sum to the desired virtual epoch size.
            # For single-process: draw sum(weights) samples per epoch.
            # For DDP: each rank draws roughly sum(weights)/world_size samples.
            total_virtual = int(train_weights.sum())
            comp_on = composition_weights is not None
            adduct_on = adduct_weights is not None and adduct_weights.max() > 1.0 + 1e-6
            if args.world_size > 1:
                rank_samples = max(1, total_virtual // args.world_size)
                generator = torch.Generator().manual_seed(args.seed + args.rank)
                if is_master:
                    print(f"  Combined oversampling enabled (DDP): adduct={adduct_on}, comp={comp_on}. "
                          f"Total virtual samples={total_virtual}, per-rank samples={rank_samples}")
            else:
                rank_samples = total_virtual
                generator = torch.Generator().manual_seed(args.seed)
                if is_master:
                    print(f"  Combined oversampling enabled: adduct={adduct_on}, comp={comp_on}. "
                          f"Virtual epoch size={rank_samples} (vs dataset size={len(train_dataset)})")

            train_sampler = WeightedRandomSampler(
                weights=train_weights,
                num_samples=rank_samples,
                replacement=True,
                generator=generator,
            )
        elif args.world_size > 1:
            train_sampler = DistributedSampler(
                train_dataset,
                num_replicas=args.world_size,
                rank=args.rank,
                shuffle=True,
            )

        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=args.num_workers,
            collate_fn=train_collate_fn,
            pin_memory=args.pin_memory and torch.cuda.is_available(),
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=test_dataset.get_collate_fn(),
            pin_memory=args.pin_memory and torch.cuda.is_available(),
        )

        if is_master:
            print(f"Train batches: {len(train_loader)}")
            print(f"Test batches: {len(test_loader)}")

    # Pre-load checkpoint metadata before building model so architecture
    # parameters (hidden_dim, num_layers, etc.) match the checkpoint.
    checkpoint_dict = None
    start_epoch = 0
    if args.resume:
        if is_master:
            print(f"Resuming from checkpoint: {args.resume}")
        checkpoint_dict = torch.load(args.resume, map_location='cpu')
        ckpt_args = checkpoint_dict.get('args', {})
        args = merge_args_with_checkpoint(args, ckpt_args, is_master=is_master)
        if is_master:
            print("  Args merged: architecture from checkpoint, training from CLI")

    # Probe fp_dim and fp_output_type from dataset cache
    probe_dataset = train_dataset if not args.test else test_dataset
    args.fp_dim = getattr(probe_dataset, 'fp_dim', config['fingerprints']['dimension'])
    args.fp_output_type = args.fp_output_type or getattr(probe_dataset, 'fp_output_type', 'count')
    if is_master:
        print(f"  Detected fp_dim={args.fp_dim}, fp_output_type={args.fp_output_type}")

    # Build model
    if is_master:
        print("Building model...")

    model = build_model(args, config)
    model = model.to(device)

    # Log element loss weights if available
    if hasattr(model, 'loss_fn') and hasattr(model.loss_fn, 'element_loss_weights_zero'):
        w0 = model.loss_fn.element_loss_weights_zero
        w1 = model.loss_fn.element_loss_weights_nonzero
        atom_types = config['formulas']['atom_types']
        w0_str = ', '.join(f"{e}={v:.2f}" for e, v in zip(atom_types, w0.tolist()))
        w1_str = ', '.join(f"{e}={v:.2f}" for e, v in zip(atom_types, w1.tolist()))
        print(f"  Element loss weights (zero):     {w0_str}")
        print(f"  Element loss weights (nonzero):  {w1_str}")

    if hasattr(model, 'loss_fn') and hasattr(model.loss_fn, 'parent_loss_gamma'):
        print(f"  Parent loss gamma: {model.loss_fn.parent_loss_gamma}")

    # Anchor encodings will be computed at the start of each epoch
    # to stay in sync with the updated peaks_encoder weights.
    # Pre-load anchor raw data once (expensive I/O).
    anchor_raw_data = None
    if not args.simple_model and args.use_anchor_conditioning:
        # Use whichever dataset is available (train in training mode, test in test-only mode)
        anchor_dataset = train_dataset if not args.test else test_dataset
        anchors = anchor_dataset.get_anchor_spectra()
        if anchors:
            config_adducts = anchor_dataset.config.get('adducts', {}).get('from_spectra_table', [])
            anchor_raw_data = prepare_anchor_batch(anchors, config_adducts, args.max_peaks, device)
            if is_master:
                print(f"Anchor spectra loaded: {len(anchors)} anchors prepared")
        elif is_master:
            print("Warning: No anchor spectra found in database.")

    if args.world_size > 1:
        model = DDP(model, device_ids=[args.local_rank] if args.local_rank >= 0 else None)

    if is_master:
        num_params = sum(p.numel() for p in model.parameters())
        print(f"Model parameters: {num_params:,}")

    # Optimizer and scheduler
    optimizer = build_optimizer(model, args)
    steps_per_epoch = len(train_loader) if train_loader is not None else 1
    scheduler = build_scheduler(optimizer, args, steps_per_epoch)

    # Determine metric direction (needed for both resume and fresh training)
    metric_mode = args.best_metric_mode
    if metric_mode == 'auto':
        if (args.best_metric == 'val_loss'
                or 'hamming' in args.best_metric
                or 'loss' in args.best_metric
                or 'mse' in args.best_metric):
            metric_mode = 'min'
        elif ('exact_match' in args.best_metric
              or 'acc' in args.best_metric
              or 'f1' in args.best_metric
              or 'precision' in args.best_metric
              or 'recall' in args.best_metric
              or 'cosine' in args.best_metric):
            metric_mode = 'max'
        else:
            metric_mode = 'min'

    # Resume from checkpoint (load weights and optimizer state)
    if args.resume:
        # Determine whether to reset optimizer state.
        # LR changes require reset because the old optimizer state includes
        # momentum buffers scaled to the old LR. Weight decay changes do NOT
        # require reset — we patch param_groups after load_checkpoint().
        reset_optimizer = (
            args.reset_optimizer
            or (args.override_lr is not None)
            or (getattr(args, '_lr_override', None) is not None)
        )

        start_epoch, _, ckpt_best_metric, ckpt_best_metric_value = load_checkpoint(
            args.resume, model, optimizer, scheduler,
            reset_optimizer=reset_optimizer,
            checkpoint_dict=checkpoint_dict,
        )
        start_epoch += 1
        if ckpt_best_metric == args.best_metric and ckpt_best_metric_value is not None:
            best_metric_value = ckpt_best_metric_value
            if is_master:
                print(f"  Restored best_metric_value ({args.best_metric}): {best_metric_value:.4f}")
        else:
            # Metric mismatch or no prior best value — initialize fresh
            best_metric_value = float('inf') if metric_mode == 'min' else float('-inf')
            if ckpt_best_metric is not None and is_master:
                print(f"  Checkpoint tracked '{ckpt_best_metric}', but now tracking '{args.best_metric}'.")
                print(f"  Discarding old best value and starting fresh.")

        # Override learning rate if CLI differs from checkpoint
        # (args._lr_override is set by merge_args_with_checkpoint when --lr
        # differs from the checkpoint's saved lr).
        lr_override = getattr(args, '_lr_override', None)
        if lr_override is not None:
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_override
            # Sync scheduler base_lrs so scheduler.step() uses the new LR
            if scheduler is not None:
                scheduler.base_lrs = [group['lr'] for group in optimizer.param_groups]
            if is_master:
                print(f"  Overriding LR: {ckpt_args.get('lr')} -> {lr_override}")

        # Legacy --override-lr takes precedence if explicitly provided
        if args.override_lr is not None:
            for param_group in optimizer.param_groups:
                param_group['lr'] = args.override_lr
            if scheduler is not None:
                scheduler.base_lrs = [group['lr'] for group in optimizer.param_groups]
            if is_master:
                print(f"  Overriding LR (legacy --override-lr): {args.lr} -> {args.override_lr}")

        # Override weight_decay if CLI differs from checkpoint
        wd_override = getattr(args, '_wd_override', None)
        if wd_override is not None:
            for param_group in optimizer.param_groups:
                param_group['weight_decay'] = wd_override
            if is_master:
                print(f"  Overriding weight_decay: {ckpt_args.get('weight_decay')} -> {wd_override}")

        # Override total epochs if requested
        if args.override_epochs is not None:
            if is_master:
                print(f"  Overriding epochs: {args.epochs} -> {args.override_epochs}")
            args.epochs = args.override_epochs

        if reset_optimizer and is_master:
            print("  Optimizer state reset (momentum buffers cleared)")

        if is_master:
            print(f"  Resuming from epoch {start_epoch}/{args.epochs}")

    # --- Test-only mode: run full evaluation and exit ---
    if args.test:
        if not args.resume:
            if is_master:
                print("Error: --test requires --resume to load a checkpoint.")
            cleanup_distributed()
            return

        if is_master:
            print("\nRunning full test evaluation...")

        test_metrics, histogram = evaluate(
            model, test_loader, device, args, is_test=True,
            anchor_raw_data=anchor_raw_data,
            element_names=config.get('formulas', {}).get('atom_types', None),
            atom_masses=torch.tensor(config.get('formulas', {}).get('atom_masses', []), dtype=torch.float32),
            fp_output_type=args.fp_output_type or config['fingerprints'].get('output_type', 'count'),
            composition_counts=config.get('formulas', {}).get('composition_counts'),
            edge_composition_threshold=getattr(args, 'edge_composition_threshold', 0.0),
        )

        if is_master:
            print_metrics(test_metrics, histogram, config=config)
            if args.test_output_metrics:
                out_path = Path(args.test_output_metrics)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with open(out_path, 'w', encoding='utf-8') as f:
                    json.dump(test_metrics, f, indent=2, ensure_ascii=False)
                print(f"Metrics written to: {out_path}")
            # Also log to TensorBoard if enabled
            if args.tensorboard:
                log_dir = Path(args.output_dir) / 'logs'
                log_dir.mkdir(parents=True, exist_ok=True)
                writer = SummaryWriter(log_dir=str(log_dir))
                for k, v in test_metrics.items():
                    if isinstance(v, (int, float)):
                        writer.add_scalar(f'test/{k}', v, start_epoch)
                writer.close()

        cleanup_distributed()
        return

    # TensorBoard
    writer = None
    if is_master and args.tensorboard:
        log_dir = Path(args.output_dir) / 'logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=str(log_dir))

    # Training loop
    if is_master:
        print("Starting training...")

    # best_metric_value is set in the load_checkpoint branch above when resuming.
    # For fresh training, initialize with the sentinel appropriate for the direction.
    if not args.resume:
        best_metric_value = float('inf') if metric_mode == 'min' else float('-inf')

    for epoch in range(start_epoch, args.epochs):
        # Ensure distributed samplers reshuffle each epoch. Also safe for
        # WeightedRandomSampler (no-op if set_epoch is absent).
        if train_sampler is not None and hasattr(train_sampler, 'set_epoch'):
            train_sampler.set_epoch(epoch)

        if is_master:
            print(f"\n{'=' * 60}")
            print(f"Epoch {epoch + 1}/{args.epochs}")
            print(f"{'=' * 60}")

        # Train
        # Prepare adduct list for unknown index lookup inside train_epoch
        adduct_list_for_train = (
            config['adducts']['from_spectra_table']
            if 'adducts' in config and 'from_spectra_table' in config['adducts']
            else None
        )

        train_metrics = train_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            args=args,
            epoch=epoch,
            writer=writer,
            rank=args.rank,
            anchor_raw_data=anchor_raw_data,
            adduct_list=adduct_list_for_train,
        )

        if is_master:
            print(f"\nEpoch {epoch + 1} summary:")
            print(f"  Total loss: {train_metrics['loss/total']:.4f}")
            print(f"  FP loss: {train_metrics['loss/fp']:.4f}")
            print(f"  Atom loss: {train_metrics['loss/atom']:.4f}")
            print(f"  Precursor atom loss: {train_metrics['loss/precursor_atom']:.4f}")
            if 'loss/precursor_rare' in train_metrics:
                print(f"  Precursor rare loss: {train_metrics['loss/precursor_rare']:.4f}")
            print(f"  Adduct loss: {train_metrics['loss/adduct']:.4f}")
            print(f"  Child adduct loss: {train_metrics['loss/child_adduct']:.4f}")
            print(f"  Parent loss: {train_metrics['loss/parent']:.4f}")
            print(f"  Mass loss: {train_metrics['loss/mass']:.4f}")
            print(f"  Time: {train_metrics['epoch_time']:.1f}s")

            # E4: log per-component train epoch metrics for train/val gap analysis
            if writer is not None:
                log_metrics(writer, train_metrics, step=epoch + 1, prefix='train/epoch')

        # Fast validation (loss only)
        if args.eval_every > 0 and (epoch + 1) % args.eval_every == 0:
            if is_master:
                print(f"\nRunning validation...")

            val_metrics, _ = evaluate(
                model, test_loader, device, args, is_test=False,
                anchor_raw_data=anchor_raw_data,
                element_names=config.get('formulas', {}).get('atom_types', None),
                atom_masses=torch.tensor(config.get('formulas', {}).get('atom_masses', []), dtype=torch.float32),
                fp_output_type=args.fp_output_type or config['fingerprints'].get('output_type', 'count'),
                composition_counts=config.get('formulas', {}).get('composition_counts'),
                edge_composition_threshold=getattr(args, 'edge_composition_threshold', 0.0),
            )

            if is_master:
                val_loss = val_metrics['val_loss']
                print(f"  Val loss: {val_loss:.4f}")
                if writer is not None:
                    # E4: log all per-component validation metrics (losses + CDDD/formula/fp/...)
                    # 'val_loss' duplicates 'loss/total', skip it to avoid overlapping curves.
                    val_metrics_to_log = {k: v for k, v in val_metrics.items() if k != 'val_loss'}
                    log_metrics(writer, val_metrics_to_log, step=epoch + 1, prefix='val')

                    # E4: explicit train/val gap for metrics present in both train and val
                    for key, val in val_metrics.items():
                        if isinstance(val, (int, float)) and key in train_metrics:
                            train_val = train_metrics[key]
                            if isinstance(train_val, (int, float)):
                                writer.add_scalar(f'gap/{key}', train_val - val, epoch + 1)
                # Extract the tracked metric from val_metrics (or use val_loss)
                tracked_metric = val_metrics.get(args.best_metric, val_loss)
                is_new_best = (
                    tracked_metric < best_metric_value
                    if metric_mode == 'min'
                    else tracked_metric > best_metric_value
                )
                if is_new_best:
                    best_metric_value = tracked_metric
                    checkpoint_path = save_checkpoint(
                        model, optimizer, scheduler, epoch + 1, args, train_metrics,
                        filename='checkpoint_best.pt',
                        best_metric=args.best_metric,
                        best_metric_value=best_metric_value,
                    )
                    print(f"  New best {args.best_metric} = {best_metric_value:.4f}! Saved: {checkpoint_path}")

        # Save checkpoint
        if is_master and (epoch + 1) % args.save_every == 0:
            checkpoint_path = save_checkpoint(
                model, optimizer, scheduler, epoch + 1, args, train_metrics,
                best_metric=args.best_metric,
                best_metric_value=best_metric_value,
            )
            print(f"Checkpoint saved: {checkpoint_path}")

    # Final save
    if is_master:
        checkpoint_path = save_checkpoint(
            model, optimizer, scheduler, args.epochs, args, train_metrics,
            best_metric=args.best_metric,
            best_metric_value=best_metric_value,
        )
        print(f"Final checkpoint saved: {checkpoint_path}")

    # Full test evaluation after training
    if is_master:
        print("\nRunning full test evaluation...")

    test_metrics, histogram = evaluate(
        model, test_loader, device, args, is_test=True,
        anchor_raw_data=anchor_raw_data,
        element_names=config.get('formulas', {}).get('atom_types', None),
        atom_masses=torch.tensor(config.get('formulas', {}).get('atom_masses', []), dtype=torch.float32),
        fp_output_type=args.fp_output_type or config['fingerprints'].get('output_type', 'count'),
        composition_counts=config.get('formulas', {}).get('composition_counts'),
        edge_composition_threshold=getattr(args, 'edge_composition_threshold', 0.0),
    )

    if is_master:
        print_metrics(test_metrics, histogram, config=config)
        if writer is not None:
            for k, v in test_metrics.items():
                if isinstance(v, (int, float)):
                    writer.add_scalar(f'test/{k}', v, args.epochs)
            writer.close()

    cleanup_distributed()


if __name__ == '__main__':
    main()
