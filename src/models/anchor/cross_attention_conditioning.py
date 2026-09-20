"""
Cross-attention conditioning from anchor spectra.
"""

import torch
import torch.nn as nn
import math


class CrossAttentionConditioning(nn.Module):
    """
    Apply anchor conditioning via cross-attention.

    The input encodings attend to the anchor condition to produce
    conditioned representations.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        """
        Args:
            hidden_dim: Hidden dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        condition: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Apply cross-attention conditioning.

        Args:
            x: Input encodings (queries), shape (B, N, C)
            condition: Anchor condition (keys/values), shape (B, K*M, C) or (K, M, C)
            mask: Optional mask for input, shape (B, N)

        Returns:
            Conditioned encodings, shape (B, N, C)
        """
        # Handle different condition shapes.
        # Callers should prefer passing (B, S, C) or (B, K, M, C) explicitly.
        # The dim==3 fallback with size(0) comparison is kept for backward
        # compatibility but is fragile when batch size B equals anchor count K.
        if condition.dim() == 4:
            # Explicit (B, K, M, C) — flatten sequence dimension
            B, K, M, C = condition.shape
            condition = condition.reshape(B, K * M, C)
        elif condition.dim() == 3 and x.size(0) != condition.size(0):
            # Best-effort backward-compatible fallback: assume (K, M, C)
            condition = condition.unsqueeze(0).expand(x.size(0), -1, -1, -1)
            B, K, M, C = condition.shape
            condition = condition.reshape(B, K * M, C)
        # else: dim == 3 and already (B, S, C) — use directly

        # Cross-attention
        attn_out, _ = self.cross_attn(x, condition, condition)
        out = self.norm(x + attn_out)

        return out


class MultiLayerConditioning(nn.Module):
    """
    Apply conditioning at multiple transformer layers.

    Can output conditions for each layer or use the same condition throughout.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        output_all_layers: bool = True,
    ):
        """
        Args:
            hidden_dim: Hidden dimension
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            dropout: Dropout probability
            output_all_layers: If True, use separate condition for each layer
        """
        super().__init__()
        self.output_all_layers = output_all_layers

        if output_all_layers:
            # Learn separate conditions for each layer
            self.layer_conditions = nn.ModuleList([
                CrossAttentionConditioning(hidden_dim, num_heads, dropout)
                for _ in range(num_layers)
            ])
        else:
            self.single_condition = CrossAttentionConditioning(hidden_dim, num_heads, dropout)

    def forward(
        self,
        layer_outputs: list,
        condition: torch.Tensor,
    ) -> list:
        """
        Apply conditioning to each layer output.

        Args:
            layer_outputs: List of layer outputs, each (B, N, C)
            condition: Anchor condition, shape (B, K*M, C) or (K, M, C)

        Returns:
            List of conditioned outputs
        """
        if self.output_all_layers:
            conditioned = []
            for i, layer_out in enumerate(layer_outputs):
                if i < len(self.layer_conditions):
                    cond_out = self.layer_conditions[i](layer_out, condition)
                    conditioned.append(cond_out)
                else:
                    # Fallback to last layer's conditioner
                    cond_out = self.layer_conditions[-1](layer_out, condition)
                    conditioned.append(cond_out)
            return conditioned
        else:
            # Use same condition for all layers
            conditioned = []
            for layer_out in layer_outputs:
                cond_out = self.single_condition(layer_out, condition)
                conditioned.append(cond_out)
            return conditioned


class ZeroCondition(nn.Module):
    """
    Learnable zero condition for unconditional anchor conditioning.

    When anchor spectra are not provided (unconditional mode), this learnable
    vector serves as the sole key/value in cross-attention, allowing the model
    to learn a default "no-anchor" state while keeping the architectural path
    identical to conditional mode.
    """

    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        self.zero_condition = nn.Parameter(torch.zeros(1, hidden_dim))

    def forward(self, batch_size: int) -> torch.Tensor:
        """
        Get zero condition for a batch.

        Returns:
            Zero condition, shape (B, 1, hidden_dim) for cross-attention
        """
        return self.zero_condition.expand(batch_size, -1).unsqueeze(1)  # (B, 1, C)