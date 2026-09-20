"""
Prediction heads that operate on query-transformer outputs.

These heads replace the CLS-based heads when ``use_query_transformer=True`` is
enabled in the MS encoder wrapper. They are designed to consume multiple query
vectors (one per element, K per CDDD) that have already attended to the full
peak set.
"""

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class ElementQueryFormulaHead(nn.Module):
    """
    Predict precursor molecular formula from element-specific query outputs.

    Input shape: (B, num_atom_types, hidden_dim), where position i along the
    query dimension corresponds to element i. Each query is passed through a
    shared trunk and a per-element count projection.

    Optional adduct conditioning (E19): when ``num_adducts`` is provided,
    an adduct condition vector is broadcast to each element query and concatenated.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_atom_types: int,
        hidden_dim_mlp: int = 256,
        dropout: float = 0.1,
        num_adducts: int = None,
        adduct_emb_dim: int = 32,
        use_adduct_mass: bool = True,
        adduct_mass_corrections: list = None,
    ):
        super().__init__()
        self.num_atom_types = num_atom_types
        self.output_epsilon = 1e-4
        self.use_adduct_conditioning = num_adducts is not None

        if self.use_adduct_conditioning:
            from .adduct_conditioner import AdductConditioner
            self.adduct_conditioner = AdductConditioner(
                num_adducts=num_adducts,
                adduct_emb_dim=adduct_emb_dim,
                use_adduct_mass=use_adduct_mass,
                adduct_mass_corrections=adduct_mass_corrections,
            )
            input_dim = hidden_dim + self.adduct_conditioner.output_dim
        else:
            input_dim = hidden_dim

        # Shared trunk for all element queries
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim_mlp),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim_mlp, hidden_dim),
        )

        # Per-element count projection (shared weights, position-aware)
        self.to_count = nn.Linear(hidden_dim, 1)
        # Initialize bias to positive value to reduce softplus bias
        nn.init.constant_(self.to_count.bias, 1.5)

    def forward(self, element_query_out: torch.Tensor, adduct_index: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            element_query_out: (B, num_atom_types, hidden_dim).
            adduct_index: (B,). Required when adduct conditioning is enabled.

        Returns:
            Atom counts, shape (B, num_atom_types).
        """
        if self.use_adduct_conditioning:
            if adduct_index is None:
                condition = torch.zeros(
                    element_query_out.size(0),
                    self.adduct_conditioner.output_dim,
                    device=element_query_out.device,
                    dtype=element_query_out.dtype,
                )
            else:
                condition = self.adduct_conditioner(adduct_index)  # (B, cond_dim)
            condition = condition.unsqueeze(1).expand(-1, self.num_atom_types, -1)
            x = torch.cat([element_query_out, condition], dim=-1)
        else:
            x = element_query_out

        h = self.trunk(x)  # (B, num_atom_types, hidden_dim)
        raw = self.to_count(h).squeeze(-1)  # (B, num_atom_types)
        return F.softplus(raw) + self.output_epsilon


class CDDDQueryPredictionHead(nn.Module):
    """
    Predict a CDDD / molecular encoding vector from K query outputs.

    The output dimension is split into K contiguous chunks, each predicted by a
    dedicated MLP acting on one query vector. This lets different queries
    specialize on different subspaces of the target encoding.
    """

    def __init__(
        self,
        hidden_dim: int,
        cddd_dim: int,
        num_queries: int,
        hidden_dim_mlp: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        if num_queries <= 0:
            raise ValueError("num_queries must be positive")
        if cddd_dim <= 0:
            raise ValueError("cddd_dim must be positive")

        self.hidden_dim = hidden_dim
        self.cddd_dim = cddd_dim
        self.num_queries = num_queries

        # Compute chunk sizes so that the output dimension is distributed as
        # evenly as possible across queries.
        base = cddd_dim // num_queries
        rem = cddd_dim % num_queries
        self.chunk_sizes: List[int] = [
            base + (1 if i < rem else 0) for i in range(num_queries)
        ]

        # One MLP per query, outputting its chunk of the CDDD vector.
        self.query_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim_mlp),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim_mlp, chunk_size),
                )
                for chunk_size in self.chunk_sizes
            ]
        )

    def forward(self, cddd_query_out: torch.Tensor) -> torch.Tensor:
        """
        Args:
            cddd_query_out: (B, num_queries, hidden_dim)

        Returns:
            CDDD vector, shape (B, cddd_dim).
        """
        B = cddd_query_out.size(0)
        chunks = []
        for i, mlp in enumerate(self.query_mlps):
            query_i = cddd_query_out[:, i, :]  # (B, hidden_dim)
            chunk_i = mlp(query_i)  # (B, chunk_size_i)
            chunks.append(chunk_i)
        return torch.cat(chunks, dim=-1)  # (B, cddd_dim)
