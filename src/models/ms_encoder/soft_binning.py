"""
Soft binning for m/z values in log space.

This module implements soft assignment of m/z values to learned bin centers,
providing smooth interpolation for unseen m/z values.
"""

import torch
import torch.nn as nn
import math


class LogSoftBin(nn.Module):
    """
    Soft binning in log space for mass spectrometry peaks.

    Transforms m/z values using log transformation, then computes soft weights
    based on Gaussian distance to learned bin centers. This provides:
    - Local continuity: slight m/z variations result in similar weights
    - Global structure: bins cover the full m/z range
    """

    def __init__(
        self,
        num_bins: int = 256,
        mz_min: float = 50.0,
        mz_max: float = 2000.0,
        sigma: float = 0.1,
        learned_bins: bool = False,
    ):
        """
        Args:
            num_bins: Number of bin centers
            mz_min: Minimum m/z value
            mz_max: Maximum m/z value
            sigma: Gaussian kernel bandwidth (in log space)
            learned_bins: If True, bin centers are learnable parameters
        """
        super().__init__()
        self.num_bins = num_bins
        self.mz_min = mz_min
        self.mz_max = mz_max
        self.sigma = sigma
        self.learned_bins = learned_bins

        # Compute bin centers in log space
        log_min = math.log(mz_min)
        log_max = math.log(mz_max)
        bin_centers = torch.linspace(log_min, log_max, num_bins)

        if learned_bins:
            self.register_parameter('bin_centers', nn.Parameter(bin_centers))
        else:
            self.register_buffer('bin_centers', bin_centers)

    def forward(self, mz: torch.Tensor) -> torch.Tensor:
        """
        Compute soft bin weights for m/z values.

        Args:
            mz: m/z values, shape (...,)

        Returns:
            Soft weights, shape (..., num_bins). Weights sum to 1 along the last dim.
        """
        # Clip m/z to valid range to avoid log of zero/negative
        mz_clipped = torch.clamp(mz, min=1e-6)
        log_mz = torch.log(mz_clipped)

        # Compute squared distances in log space
        # (..., 1) - (1, num_bins) -> (..., num_bins)
        distances_sq = (log_mz.unsqueeze(-1) - self.bin_centers) ** 2

        # Gaussian soft assignment
        weights = torch.exp(-distances_sq / (2 * self.sigma ** 2))

        # Normalize to sum to 1
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)

        return weights

    def get_center_embeddings(self, embedding_dim: int) -> torch.Tensor:
        """
        Get bin center embeddings for weighted sum.

        Returns:
            Bin embeddings of shape (num_bins, embedding_dim)
        """
        # Exponential in log space to get back to linear m/z
        centers_linear = torch.exp(self.bin_centers)
        # Normalize to [0, 1] range for embedding
        centers_normalized = (centers_linear - self.mz_min) / (self.mz_max - self.mz_min)
        # Project to embedding dimension (simple linear projection)
        # In practice, these would be used as keys in attention
        return centers_normalized.unsqueeze(-1).expand(-1, embedding_dim)