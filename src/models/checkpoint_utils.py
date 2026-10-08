"""Utilities for rebuilding a pretrained MS encoder from a training checkpoint.

Extracted from scripts/tests/dump_per_sample_preds.py so that inference-side
scripts (cache generation, evaluation, flow matching) share one canonical
implementation of checkpoint -> model reconstruction, including the
simple/complex peak-encoding auto-detection.
"""

import sys

import torch
import torch.nn as nn

from .ms_encoder_wrapper import MSEncoderWrapper
from .ms_encoder.peaks_encoder import PeaksEncoder


def _simple_peaks_forward(self, mz, intensity, collision_energy=None, is_nce=None,
                          ion_mode=None, adduct=None, precursor_mask=None):
    """PeaksEncoder.forward without bin_emb and delta_emb (v41/v42 simple encoding).

    mz_abs = MLP(fourier(log m/z)); peak_emb = mz_abs + intensity_emb.
    Condition embeddings identical to the original forward.
    """
    B, N = mz.shape

    # 1. m/z absolute embedding: Fourier features only (no soft-bin concat)
    log_mz = torch.log(mz.clamp(min=1e-6))
    fourier_feat = self.fourier(log_mz)            # (B, N, 2*num_fourier_freqs)
    mz_abs = self.mz_abs_mlp(fourier_feat)         # (B, N, hidden_dim)

    # 2. (removed) delta embedding
    # 3. Intensity embedding
    intensity_emb = self.intensity_mlp(intensity.unsqueeze(-1))

    peak_emb = mz_abs + intensity_emb

    # 4. Collision energy
    if collision_energy is not None:
        if collision_energy.dim() == 1:
            collision_energy = collision_energy.unsqueeze(-1)
        if is_nce is not None:
            if is_nce.dim() == 1:
                is_nce = is_nce.unsqueeze(-1)
            ce_input = torch.cat([collision_energy, is_nce], dim=-1)
        else:
            ce_input = torch.cat([collision_energy, torch.zeros_like(collision_energy)], dim=-1)
        ce_emb = self.collision_energy_mlp(ce_input)
        unknown_mask = (collision_energy.squeeze(-1) < 0).unsqueeze(-1)
        if unknown_mask.any():
            default_emb = self.unknown_ce_embed.expand(B, -1)
            ce_emb = torch.where(unknown_mask, default_emb, ce_emb)
        peak_emb = peak_emb + ce_emb.unsqueeze(1)
    else:
        peak_emb = peak_emb + self.unknown_ce_embed.expand(B, -1).unsqueeze(1)

    # 5. Ion mode
    if ion_mode is not None:
        peak_emb = peak_emb + self.ion_mode_emb(ion_mode).unsqueeze(1)

    # 6. Adduct on precursor peak
    if adduct is not None and precursor_mask is not None:
        peak_emb = peak_emb + self.adduct_emb(adduct).unsqueeze(1) * precursor_mask.unsqueeze(-1)

    # 7. Precursor token
    if precursor_mask is not None:
        peak_emb = peak_emb + self.precursor_token * precursor_mask.unsqueeze(-1)

    # 8. CLS
    cls_emb = self.cls_token.expand(B, -1, -1)
    return torch.cat([cls_emb, peak_emb], dim=1)


def build_ms_encoder_from_checkpoint(checkpoint, config, fp_dim, fp_output_type, device):
    """Rebuild an MSEncoderWrapper from a training checkpoint.

    Architecture hyperparameters are taken from ``checkpoint['args']``; data
    dependent dimensions (adduct counts, atom types, masses) come from the
    dataset ``config`` dict. Simple-encoding checkpoints (v41/v42, detected via
    the first-layer input width of ``peaks_encoder.mz_abs_mlp``) get their
    ``PeaksEncoder.forward`` patched accordingly.

    Args:
        checkpoint: Loaded checkpoint dict (must contain 'model_state_dict',
            optionally 'args').
        config: Dataset config dict (dataset_config_*.json).
        fp_dim: Fingerprint / molecular encoding output dimension.
        fp_output_type: 'continuous' (CDDD regression) or 'count'.
        device: Target device.

    Returns:
        The model in eval mode on ``device`` (weights NOT frozen; callers that
        only need inference should call ``model.requires_grad_(False)``).
    """
    ckpt_args = checkpoint.get('args', {})
    sd = checkpoint['model_state_dict']

    mz_in = sd['peaks_encoder.mz_abs_mlp.0.weight'].shape[1]
    is_simple = (mz_in == 48)
    print(f"  Encoding detected: {'SIMPLE (fourier only)' if is_simple else 'COMPLEX (bin+delta+fourier)'} (mz_abs in={mz_in})",
          file=sys.stderr)

    model = MSEncoderWrapper(
        hidden_dim=ckpt_args.get('hidden_dim', 256),
        num_transformer_layers=ckpt_args.get('num_layers', 8),
        num_heads=ckpt_args.get('num_heads', 8),
        num_soft_bins=ckpt_args.get('num_soft_bins', 256),
        num_fourier_freqs=ckpt_args.get('num_fourier_freqs', 24),
        use_anchor_conditioning=ckpt_args.get('use_anchor_conditioning', False),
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
        dropout=ckpt_args.get('dropout', 0.1),
        use_query_transformer=ckpt_args.get('use_query_transformer', False),
        num_query_transformer_layers=ckpt_args.get('num_query_transformer_layers', 1),
        num_element_queries=ckpt_args.get('num_element_queries', None),
        num_cddd_queries=ckpt_args.get('num_cddd_queries', 8),
        query_attention_heads=ckpt_args.get('query_attention_heads', None),
        use_adduct_conditioning=ckpt_args.get('use_adduct_conditioning', False),
        adduct_emb_dim=ckpt_args.get('adduct_emb_dim', 32),
        rare_elements=config['formulas'].get('rare_elements'),
        rare_element_bins=config['formulas'].get('rare_element_bins'),
        rare_element_class_weights=config['formulas'].get('rare_element_class_weights'),
        rare_element_class_to_count=config['formulas'].get('rare_element_class_to_count'),
        lambda_rare_count=ckpt_args.get('lambda_rare_count', 1.0),
    )

    if is_simple:
        # Swap mz_abs_mlp first layer to 48-dim input and patch forward
        pe = model.peaks_encoder
        old = pe.mz_abs_mlp[0]
        pe.mz_abs_mlp[0] = nn.Linear(48, old.out_features, bias=True)
        PeaksEncoder.forward = _simple_peaks_forward

    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        print(f"  [WARN] missing keys: {missing[:5]}")
    if unexpected:
        print(f"  [WARN] unexpected keys: {unexpected[:5]}")

    return model.to(device).eval()
