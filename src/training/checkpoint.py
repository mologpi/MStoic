"""Checkpoint save/load utilities."""

from pathlib import Path
import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP


def save_checkpoint(model, optimizer, scheduler, epoch, args, metrics=None, filename=None,
                    best_val_loss=None, best_metric=None, best_metric_value=None):
    """Save model checkpoint.

    Args:
        model: Model to save (may be wrapped in DDP/DataParallel).
        optimizer: Optimizer state to save.
        scheduler: LR scheduler state to save (optional).
        epoch: Current epoch number.
        args: Training arguments (must have checkpoint_dir or output_dir).
        metrics: Dict of metrics to save (optional).
        filename: Custom filename (default: checkpoint_epoch_{epoch}.pt).
        best_val_loss: Best validation loss seen so far (optional, legacy).
        best_metric: Name of the metric used for best model selection (optional).
        best_metric_value: Best value of the tracked metric (optional).

    Returns:
        Path to saved checkpoint file.
    """
    checkpoint_dir = Path(args.checkpoint_dir or args.output_dir) / 'checkpoints'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if filename is None:
        filename = f'checkpoint_epoch_{epoch}.pt'
    checkpoint_path = checkpoint_dir / filename

    # Handle DDP / DataParallel model
    model_to_save = model.module if isinstance(model, (DDP, nn.DataParallel)) else model

    # Strip internal bookkeeping attributes before saving to keep checkpoint clean
    args_dict = vars(args).copy()
    for internal_key in ('_argparse_defaults', '_lr_override', '_wd_override'):
        args_dict.pop(internal_key, None)

    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model_to_save.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'args': args_dict,
        'metrics': metrics or {},
        'best_val_loss': best_val_loss,
        'best_metric': best_metric,
        'best_metric_value': best_metric_value,
    }

    torch.save(checkpoint, checkpoint_path)
    return checkpoint_path


def _remap_atom_count_head_keys(state_dict):
    """Migrate old AtomCountHead (2-layer MLP) keys to new architecture.

    Old checkpoint keys (pre-refactor):
        ...mlp.0.weight   -> first Linear (hidden_dim -> hidden_dim_mlp)
        ...mlp.2.weight   -> last Linear  (hidden_dim_mlp -> num_atom_types)

    New architecture keys:
        ...trunk.0.weight -> first hidden Linear
        ...to_elements.weight -> output Linear

    This allows resuming from checkpoints saved before the AtomCountHead
    architecture change without discarding the learned first-layer and
    output-layer weights. New layers (extra hidden layer, element_mixer)
    will be randomly initialized, which is safe for fine-tuning.
    """
    remapped = {}
    migrated = []
    for key, value in state_dict.items():
        if 'fragment_tree_head.atom_count_head.mlp.0.' in key:
            new_key = key.replace('mlp.0.', 'trunk.0.')
            remapped[new_key] = value
            migrated.append(f"{key} -> {new_key}")
        elif 'fragment_tree_head.atom_count_head.mlp.2.' in key:
            new_key = key.replace('mlp.2.', 'to_elements.')
            remapped[new_key] = value
            migrated.append(f"{key} -> {new_key}")
        else:
            remapped[key] = value
    if migrated:
        print(f"[INFO] Migrated {len(migrated)} AtomCountHead keys from old checkpoint format.")
    return remapped


def _migrate_collision_energy_mlp(state_dict):
    """Migrate old collision-energy MLP from 1-D input to 2-D input.

    Older checkpoints saved `peaks_encoder.collision_energy_mlp.0.weight`
    with shape (hidden_dim, 1) because the encoder originally only consumed
    the CE value. The current model consumes [ce_value, is_nce_flag] and
    expects shape (hidden_dim, 2). Pad the second input dimension with zeros
    so the old CE behavior is preserved (is_nce=0 reproduces the original
    forward pass).
    """
    weight_key = 'peaks_encoder.collision_energy_mlp.0.weight'
    if weight_key not in state_dict:
        return state_dict
    weight = state_dict[weight_key]
    if weight.dim() != 2 or weight.shape[1] == 2:
        return state_dict
    # Pad from (hidden_dim, 1) -> (hidden_dim, 2)
    padded = torch.nn.functional.pad(weight, (0, 1, 0, 0), mode='constant', value=0.0)
    state_dict[weight_key] = padded
    print(f"[INFO] Migrated collision_energy_mlp input dim: {tuple(weight.shape)} -> {tuple(padded.shape)}")
    return state_dict


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None, reset_optimizer=False, checkpoint_dict=None):
    """Load model checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file.
        model: Model to load weights into.
        optimizer: Optimizer to restore state (optional).
        scheduler: Scheduler to restore state (optional).
        reset_optimizer: If True, skip restoring optimizer state (useful when
            changing LR or other hyperparameters on resume).
        checkpoint_dict: Pre-loaded checkpoint dict (optional). If provided,
            skips torch.load. Used when checkpoint was already loaded to read
            args before model construction.

    Returns:
        (epoch, metrics, best_metric, best_metric_value) from checkpoint.
    """
    if checkpoint_dict is None:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
    else:
        checkpoint = checkpoint_dict

    # Migrate old AtomCountHead weights if present
    checkpoint['model_state_dict'] = _remap_atom_count_head_keys(checkpoint['model_state_dict'])

    # Migrate old collision-energy MLP weights if present
    checkpoint['model_state_dict'] = _migrate_collision_energy_mlp(checkpoint['model_state_dict'])

    missing, unexpected = model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    if missing:
        print(f"[WARN] Missing keys in checkpoint: {missing[:10]}{'...' if len(missing) > 10 else ''}")
    if unexpected:
        print(f"[WARN] Unexpected keys in checkpoint: {unexpected[:10]}{'...' if len(unexpected) > 10 else ''}")

    if not reset_optimizer:
        if optimizer and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if scheduler and 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict']:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    best_metric = checkpoint.get('best_metric', None)
    best_metric_value = checkpoint.get('best_metric_value', None)

    # Backward compatibility: old checkpoints only have best_val_loss
    if best_metric is None and 'best_val_loss' in checkpoint:
        best_metric = 'val_loss'
        if best_metric_value is None:
            best_metric_value = checkpoint['best_val_loss']

    return checkpoint['epoch'], checkpoint.get('metrics', {}), best_metric, best_metric_value
