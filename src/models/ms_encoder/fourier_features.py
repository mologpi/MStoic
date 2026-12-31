"""
Fourier features for encoding continuous values.

Multi-scale behaviour note:
Frequencies are dyadic (2^0 .. 2^(k-1)) applied to log(m/z) with angles in radians.
Low and mid bands preserve smooth phase variation under ppm-level perturbations,
while the highest bands undergo multi-cycle phase shifts under tens of ppm and coarse
float32 angle rounding at the top end. Training with independent per-peak m/z jitter
(e.g., +/-20 ppm) randomizes high-band phases each epoch and encourages reliance on
smooth lower-frequency bands and global spectral context.
"""

import torch
import torch.nn as nn


class FourierFeatures(nn.Module):
    """
    Generate Fourier features for positional encoding.

    Given a continuous value (e.g., log(m/z)), compute its Fourier features
    to capture periodic patterns. This helps the model learn meaningful
    relationships based on the magnitude of m/z values.
    """

    def __init__(self, num_frequencies: int = 16, include_sign: bool = True):
        """
        Args:
            num_frequencies: Number of Fourier frequencies to use
            include_sign: Whether to include sign information (default True)
        """
        super().__init__()
        self.num_frequencies = num_frequencies
        self.include_sign = include_sign

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Continuous values, shape (B, N)

        Returns:
            Fourier features, shape (B, N, num_frequencies * 2)
        """
        # Reshape to (B*N,) for simpler processing
        original_shape = x.shape  # (B, N)
        B, N = original_shape
        x_flat = x.reshape(-1)  # (B*N,)

        # Generate frequencies
        freqs = 2 ** torch.arange(self.num_frequencies, device=x.device, dtype=x.dtype)
        # freqs shape: (num_frequencies,)

        # Compute Fourier features for flat input
        angles = x_flat.unsqueeze(-1) * freqs.unsqueeze(0)  # (B*N, num_frequencies)

        features = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        # features shape: (B*N, num_frequencies * 2)

        # Reshape back to (B, N, num_frequencies * 2)
        return features.reshape(B, N, -1)


def fourier_encode(x: torch.Tensor, num_frequencies: int = 16) -> torch.Tensor:
    """
    Utility function for Fourier encoding.

    Args:
        x: Continuous values, shape (...,)
        num_frequencies: Number of Fourier frequencies

    Returns:
        Fourier features, shape (..., num_frequencies * 2)
    """
    return FourierFeatures(num_frequencies=num_frequencies)(x)