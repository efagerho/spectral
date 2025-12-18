"""
Process module for spectral data processing.
"""

from .spectral_utils import sort_and_deduplicate_wavelengths, pca_to_rgb

__all__ = ["sort_and_deduplicate_wavelengths", "pca_to_rgb"]
