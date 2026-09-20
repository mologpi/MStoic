"""
Anchor conditioning modules.

This module implements:
1. DynamicAggregator: aggregates anchor encodings from (K, N, C) to (K, M, C)
2. CrossAttentionConditioning: applies anchor conditioning via cross-attention
"""

import torch
import torch.nn as nn


class DynamicAggregator(nn.Module):
    """
    Dynamically aggregate peak encodings into fewer representative vectors.

    Uses learnable query tokens to attend over the peak dimension,
    producing M aggregated vectors per spectrum.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_aggregated: int = 4,
    ):
        """
        Args:
            hidden_dim: Hidden dimension
            num_heads: Number of attention heads
            num_aggregated: Number M of aggregated vectors per spectrum
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_aggregated = num_aggregated

        # Learnable query tokens
        self.query_tokens = nn.Parameter(torch.randn(num_aggregated, hidden_dim))

        # Multi-head attention for aggregation
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True,
        )

    def forward(self, anchor_encodings: torch.Tensor) -> torch.Tensor:
        """
        Aggregate anchor encodings.

        Args:
            anchor_encodings: Anchor peak encodings, shape (K, N, C)

        Returns:
            Aggregated encodings, shape (K, M, C)
        """
        K, N, C = anchor_encodings.shape

        # Expand query tokens to match batch size
        queries = self.query_tokens.unsqueeze(0).expand(K, -1, -1)  # (K, M, C)

        # Cross-attention: queries attend to anchor encodings
        aggregated, attn_weights = self.attn(queries, anchor_encodings, anchor_encodings)
        # aggregated: (K, M, C)

        return aggregated


class AggregatorMLP(nn.Module):
    """
    MLP-based aggregator as an alternative to attention-based aggregation.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_aggregated: int = 4,
    ):
        super().__init__()
        self.num_aggregated = num_aggregated

        # Separate MLPs for each aggregated token
        self.mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for _ in range(num_aggregated)
        ])

    def forward(self, encodings: torch.Tensor) -> torch.Tensor:
        """
        Aggregate using learned MLPs.

        Args:
            encodings: Peak encodings, shape (K, N, C)

        Returns:
            Aggregated encodings, shape (K, M, C)
        """
        K, N, C = encodings.shape

        # Apply each MLP to all positions, then pool
        outputs = []
        for mlp in self.mlps:
            transformed = mlp(encodings)  # (K, N, C)
            pooled = transformed.max(dim=1)[0]  # (K, C)
            outputs.append(pooled)

        return torch.stack(outputs, dim=1)  # (K, M, C)


class MeanAggregator(nn.Module):
    """
    Simple mean/max pooling aggregator.
    """

    def __init__(
        self,
        num_aggregated: int = 4,
        pool_type: str = 'max',  # 'max' or 'mean'
    ):
        super().__init__()
        self.num_aggregated = num_aggregated
        self.pool_type = pool_type

    def forward(self, encodings: torch.Tensor) -> torch.Tensor:
        """
        Args:
            encodings: Peak encodings, shape (K, N, C)

        Returns:
            Aggregated encodings, shape (K, M, C) where M=num_aggregated
            Each aggregated vector is tiled M times (simple approach)
        """
        if self.pool_type == 'max':
            pooled = encodings.max(dim=1)[0]  # (K, C)
        else:
            pooled = encodings.mean(dim=1)  # (K, C)

        # Tile to M vectors
        pooled = pooled.unsqueeze(1).expand(-1, self.num_aggregated, -1)  # (K, M, C)
        return pooled