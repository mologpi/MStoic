"""
Transformer encoder for mass spectrometry spectra.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from ..anchor.cross_attention_conditioning import CrossAttentionConditioning


class TransformerEncoder(nn.Module):
    """
    Transformer encoder for processing peak embeddings.

    Uses standard transformer encoder architecture with optional
    cross-attention conditioning from anchor spectra.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        feedforward_dim: Optional[int] = None,
        dropout: float = 0.1,
    ):
        """
        Args:
            hidden_dim: Hidden dimension
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            feedforward_dim: Feedforward dimension (defaults to 4 * hidden_dim)
            dropout: Dropout probability
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        if feedforward_dim is None:
            feedforward_dim = hidden_dim * 4

        # Build transformer layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,  # Pre-norm for better training stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Input embeddings, shape (B, N, hidden_dim)
            mask: Attention mask, shape (B, N), True means masked

        Returns:
            Encoded representations, shape (B, N, hidden_dim)
        """
        # Convert mask to attention mask format for nn.TransformerEncoder
        # True means "masked" (don't attend), but transformer expects False for padding
        if mask is not None:
            # Ensure mask is bool type before bitwise NOT
            # mask: True = valid peak, False = padding (to be ignored)
            mask = mask.bool()
            src_key_padding_mask = ~mask  # (B, N) — True = padding, False = valid
        else:
            src_key_padding_mask = None

        output = self.transformer(x, src_key_padding_mask=src_key_padding_mask)
        return output


class TransformerEncoderWithConditioning(nn.Module):
    """
    Transformer encoder with cross-attention conditioning from anchors.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        feedforward_dim: Optional[int] = None,
        dropout: float = 0.1,
        num_cross_attention_heads: Optional[int] = None,
    ):
        """
        Args:
            hidden_dim: Hidden dimension
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            feedforward_dim: Feedforward dimension
            dropout: Dropout probability
            num_cross_attention_heads: Number of heads for cross-attention (defaults to num_heads)
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        if feedforward_dim is None:
            feedforward_dim = hidden_dim * 4

        if num_cross_attention_heads is None:
            num_cross_attention_heads = num_heads

        # Self-attention layers
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=feedforward_dim,
                dropout=dropout,
                activation='gelu',
                batch_first=True,
                norm_first=True,
            )
            for _ in range(num_layers)
        ])

        # Cross-attention layers (one per transformer layer)
        # Uses CrossAttentionConditioning which handles condition shape expansion
        # and includes its own LayerNorm + residual connection.
        self.cross_attention_layers = nn.ModuleList([
            CrossAttentionConditioning(
                hidden_dim=hidden_dim,
                num_heads=num_cross_attention_heads,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])

        self_norms = [nn.LayerNorm(hidden_dim) for _ in range(num_layers)]
        self.ffn_norms = [nn.LayerNorm(hidden_dim) for _ in range(num_layers)]
        self.norms = nn.ModuleList([
            nn.ModuleDict({
                'self_norm': sn,
                'ffn_norm': fn,
            })
            for sn, fn in zip(self_norms, self.ffn_norms)
        ])

    def forward(
        self,
        x: torch.Tensor,
        condition: torch.Tensor = None,
        mask: Optional[torch.Tensor] = None,
        output_all_layers: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            x: Input embeddings, shape (B, N, hidden_dim)
            condition: Conditioning from anchors, shape (B, K*M, hidden_dim) or None
            mask: Attention mask, shape (B, N), True means masked
            output_all_layers: If True, return all layer outputs

        Returns:
            Encoded representations, shape (B, N, hidden_dim) or list of shapes if output_all_layers
        """
        if mask is not None:
            mask = mask.bool()
            src_key_padding_mask = ~mask
        else:
            src_key_padding_mask = None

        outputs = []
        for i, (layer, cross_layer) in enumerate(zip(self.layers, self.cross_attention_layers)):
            norm_dict = self.norms[i]

            # Pre-norm self-attention
            x_norm = norm_dict['self_norm'](x)
            x = x + layer.self_attn(x_norm, x_norm, x_norm, key_padding_mask=src_key_padding_mask)[0]

            # Cross-attention conditioning (if condition provided)
            # CrossAttentionConditioning handles its own norm + residual,
            # and expands condition shape from (K, M, C) to (B, K*M, C).
            if condition is not None:
                x = cross_layer(x, condition)

            # Pre-norm FFN
            x = x + layer.linear2(F.gelu(layer.linear1(norm_dict['ffn_norm'](x))))

            if output_all_layers:
                outputs.append(x)

        if output_all_layers:
            return outputs
        return x


# Alias for backwards compatibility
MSEncoderTransformer = TransformerEncoder