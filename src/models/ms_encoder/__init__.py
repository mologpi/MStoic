"""
Peak embedding modules for mass spectrometry data.

This module handles the tokenization and embedding of mass spectrometry peaks,
including m/z values, intensities, and various condition features.
"""

from .peaks_encoder import PeaksEncoder
from .fourier_features import FourierFeatures, fourier_encode

__all__ = ['PeaksEncoder', 'FourierFeatures', 'fourier_encode']