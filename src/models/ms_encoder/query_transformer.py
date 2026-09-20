"""
Query Transformer for mass spectrometry encoding.

A small stack of cross-attention layers that allows a set of learnable queries
to aggregate information from all peak embeddings. This is used to replace the
single CLS-token pooling for tasks that benefit from multiple, semantically
dedicated read-out vectors (e.g. one query per element for formula prediction,
multiple queries for CDDD chunks).
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class QueryTransformerLayer(nn.Module):
    """Single cross-attention layer with pre-norm and feed-forward network."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        activation: str = "gelu",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Separate layer norms for queries and key/value sequence to keep the
        # two streams independently normalized (they come from different
        # semantic spaces: learned queries vs. peak embeddings).
        self.norm_q = nn.LayerNorm(hidden_dim)
        self.norm_kv = nn.LayerNorm(hidden_dim)
        self.dropout1 = nn.Dropout(dropout)

        ffn_dim = hidden_dim * 4
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU() if activation == "gelu" else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        queries: torch.Tensor,
        kv: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            queries: (B, Q, C)
            kv: (B, N, C) keys/values, typically the full transformer output
                including CLS and all peaks.
            mask: (B, N) bool tensor, True means valid position.

        Returns:
            Updated queries, shape (B, Q, C).
        """
        if mask is not None:
            # nn.MultiheadAttention expects True for padding positions to ignore.
            key_padding_mask = ~mask.bool()
        else:
            key_padding_mask = None

        # Pre-norm cross-attention
        q_norm = self.norm_q(queries)
        kv_norm = self.norm_kv(kv)
        attn_out, _ = self.cross_attn(
            q_norm,
            kv_norm,
            kv_norm,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        queries = queries + self.dropout1(attn_out)

        # Pre-norm feed-forward
        ffn_out = self.ffn(self.norm2(queries))
        queries = queries + self.dropout2(ffn_out)

        return queries


class QueryTransformer(nn.Module):
    """
    Stack of query transformer layers.

    The module keeps the key/value sequence fixed across layers and only
    updates the query representations.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        num_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                QueryTransformerLayer(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        queries: torch.Tensor,
        kv: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            queries: (B, Q, C)
            kv: (B, N, C)
            mask: (B, N) bool tensor, True means valid.

        Returns:
            Updated queries, shape (B, Q, C).
        """
        for layer in self.layers:
            queries = layer(queries, kv, mask=mask)
        return queries
