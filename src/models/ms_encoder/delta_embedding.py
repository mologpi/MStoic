"""
Delta embedding for pairwise m/z differences.

This module computes all pairwise m/z differences between peaks and encodes them
using Fourier features, then aggregates using max pooling.
"""

import torch
import torch.nn as nn

from .fourier_features import fourier_encode


class DeltaEmbedding(nn.Module):
    """
    Encode pairwise m/z differences between peaks.

    For a spectrum with N peaks, computes all NxN pairwise differences,
    encodes them with Fourier features, and aggregates to per-peak embeddings.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_frequencies: int = 16,
        aggregation: str = 'max',
        delta_min: float = 0.001,
        delta_max: float = 10000.0,
    ):
        """
        Args:
            hidden_dim: Output dimension for peak embeddings
            num_frequencies: Number of Fourier frequencies for encoding
            aggregation: Aggregation method ('max' or 'mean')
            delta_min: Minimum clamp value for pairwise m/z differences (Da).
                Prevents log(0) for self-differences (diagonal) and avoids
                numerical issues with extremely small deltas. Default 0.001 Da.
            delta_max: Maximum clamp value for pairwise m/z differences (Da).
                Prevents extreme Fourier feature magnitudes for very large
                m/z differences (e.g. precursor vs. tiny fragment).
                Default 10000 Da covers the full m/z range up to 20000 Da.
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_frequencies = num_frequencies
        self.aggregation = aggregation
        self.delta_min = delta_min
        self.delta_max = delta_max

        # Input: absolute delta (num_frequencies * 2) + sign (1)
        input_dim = num_frequencies * 2 + 1

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, mz: torch.Tensor) -> torch.Tensor:
        """
        Compute delta embeddings for peaks.

        Args:
            mz: m/z values, shape (B, N)

        Returns:
            Delta embeddings, shape (B, N, hidden_dim)
        """
        B, N = mz.shape

        # Compute pairwise differences: delta[i,j] = mz[i] - mz[j]
        # Shape: (B, N, N)
        delta = mz.unsqueeze(2) - mz.unsqueeze(1)  # (B, N, N)

        # Split into absolute value and sign
        delta_abs = torch.abs(delta)  # (B, N, N)
        delta_sign = torch.sign(delta)  # (B, N, N), values in {-1, 0, 1}

        # Encode absolute value with Fourier features
        # Reshape for batch processing: (B, N*N, )
        delta_abs_flat = delta_abs.reshape(B, -1)  # (B, N*N)

        # Clamp pairwise differences to avoid extreme values before log transform.
        # delta_min prevents log(0) on self-differences (diagonal where delta=0).
        # delta_max prevents overflow for very large m/z differences.
        delta_abs_clamped = torch.clamp(delta_abs_flat, min=self.delta_min, max=self.delta_max)
        delta_fourier = fourier_encode(
            torch.log1p(delta_abs_clamped),  # log1p for stability
            num_frequencies=self.num_frequencies
        )  # (B, N*N, num_frequencies*2)

        # Reshape back to (B, N, N, num_frequencies*2)
        delta_fourier = delta_fourier.reshape(B, N, N, -1)

        # Expand sign to match dimensions
        delta_sign_expanded = delta_sign.unsqueeze(-1)  # (B, N, N, 1)

        # Concatenate Fourier features and sign
        delta_features = torch.cat([delta_fourier, delta_sign_expanded], dim=-1)
        # Shape: (B, N, N, num_frequencies*2 + 1)

        # MLP transformation
        delta_encoded = self.mlp(delta_features)  # (B, N, N, hidden_dim)

        # Aggregate across the second dimension (j -> i)
        if self.aggregation == 'max':
            # Max pooling across the second axis
            # delta_encoded: (B, N, N, hidden_dim) -> (B, N, hidden_dim)
            delta_aggregated = delta_encoded.max(dim=2)[0]
        elif self.aggregation == 'mean':
            delta_aggregated = delta_encoded.mean(dim=2)
        else:
            raise ValueError(f"Unknown aggregation: {self.aggregation}")

        return delta_aggregated