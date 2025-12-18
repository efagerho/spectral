"""
Spectral data processing utilities.

This module provides functions for processing hyperspectral image data.
"""

from pathlib import Path
from typing import Union, Tuple
import numpy as np
import torch


def sort_and_deduplicate_wavelengths(
    npz_path: Union[str, Path], deduplication_method: str = "first"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load a .npz file, sort wavelengths in increasing order, and deduplicate channels.

    This function loads a hyperspectral image cube and its corresponding wavelengths,
    sorts the wavelengths in increasing order, and removes duplicate wavelength channels.
    The image cube is reordered to match the sorted wavelengths.

    Args:
        npz_path: Path to the .npz file containing 'cube' and 'wls' arrays
        deduplication_method: Method for handling duplicate wavelengths.
                             'first' - keep the first occurrence of each wavelength
                             'last' - keep the last occurrence of each wavelength
                             'mean' - average all channels with the same wavelength
                             Default is 'first'

    Returns:
        tuple: (sorted_cube, sorted_wls) where:
            - sorted_cube: numpy array of shape (H, W, N) where N is the number
                          of unique wavelengths after sorting and deduplication
            - sorted_wls: numpy array of shape (N,) containing unique wavelengths
                         in increasing order

    Raises:
        FileNotFoundError: If the .npz file doesn't exist
        KeyError: If 'cube' or 'wls' keys are missing from the .npz file
        ValueError: If deduplication_method is not one of ['first', 'last', 'mean']

    Example:
        >>> sorted_cube, sorted_wls = sort_and_deduplicate_wavelengths('data/124020501_align.npz')
        >>> print(f"Original shape: (1024, 1280, 53)")
        >>> print(f"Sorted shape: {sorted_cube.shape}")
        >>> print(f"Unique wavelengths: {len(sorted_wls)}")
    """
    if deduplication_method not in ["first", "last", "mean"]:
        raise ValueError(
            f"deduplication_method must be one of ['first', 'last', 'mean'], "
            f"got '{deduplication_method}'"
        )

    # Load the .npz file
    npz_path = Path(npz_path)
    if not npz_path.exists():
        raise FileNotFoundError(f"File not found: {npz_path}")

    data = np.load(npz_path)

    if "cube" not in data:
        raise KeyError("'cube' key not found in .npz file")
    if "wls" not in data:
        raise KeyError("'wls' key not found in .npz file")

    cube = data["cube"]
    wls = data["wls"]

    # Validate shapes
    if len(cube.shape) != 3:
        raise ValueError(f"Expected 3D cube, got shape {cube.shape}")
    if len(wls.shape) != 1:
        raise ValueError(f"Expected 1D wavelength array, got shape {wls.shape}")
    if cube.shape[2] != wls.shape[0]:
        raise ValueError(
            f"Number of channels in cube ({cube.shape[2]}) doesn't match "
            f"number of wavelengths ({wls.shape[0]})"
        )

    # Get unique wavelengths and their indices
    unique_wls, indices = np.unique(wls, return_index=True)

    # Sort unique wavelengths
    sort_order = np.argsort(unique_wls)
    sorted_unique_wls = unique_wls[sort_order]

    # Handle deduplication
    if deduplication_method == "first":
        # Get indices of first occurrence of each unique wavelength
        # Then sort by wavelength
        first_indices = indices[sort_order]
        sorted_cube = cube[:, :, first_indices]
        sorted_wls = sorted_unique_wls

    elif deduplication_method == "last":
        # Get indices of last occurrence of each unique wavelength
        # We need to reverse the array, get unique, then reverse back
        reversed_wls = wls[::-1]
        reversed_cube = cube[:, :, ::-1]
        unique_reversed_wls, reversed_indices = np.unique(
            reversed_wls, return_index=True
        )
        # Convert back to original indices
        last_indices = len(wls) - 1 - reversed_indices
        # Sort by wavelength
        sort_order = np.argsort(unique_reversed_wls)
        sorted_cube = cube[:, :, last_indices[sort_order]]
        sorted_wls = unique_reversed_wls[sort_order]

    elif deduplication_method == "mean":
        # Average all channels with the same wavelength
        sorted_cube = np.zeros(
            (cube.shape[0], cube.shape[1], len(sorted_unique_wls)), dtype=cube.dtype
        )

        for i, wl in enumerate(sorted_unique_wls):
            # Find all channels with this wavelength
            mask = wls == wl
            # Average them
            sorted_cube[:, :, i] = np.mean(cube[:, :, mask], axis=2)

        sorted_wls = sorted_unique_wls

    return sorted_cube, sorted_wls


def pca_to_rgb(
    image: Union[np.ndarray, torch.Tensor], n_components: int = 3
) -> torch.Tensor:
    """
    Convert an N-channel hyperspectral image to a 3-channel RGB image using PCA.

    This function performs Principal Component Analysis (PCA) on a hyperspectral
    image cube and projects it to a lower-dimensional space (default 3 channels
    for RGB visualization). The top N principal components are used to preserve
    the maximum variance in the data.

    Args:
        image: Input hyperspectral image as numpy array or PyTorch tensor.
               Shape: (H, W, N) where H=height, W=width, N=number of channels
        n_components: Number of principal components to use (default: 3 for RGB)

    Returns:
        torch.Tensor: Projected image with shape (H, W, n_components) as PyTorch tensor

    Raises:
        ValueError: If image doesn't have 3 dimensions or has fewer channels than n_components
        TypeError: If image is not a numpy array or PyTorch tensor

    Example:
        >>> import numpy as np
        >>> # Create a 10-channel hyperspectral image
        >>> H, W, N = 256, 256, 10
        >>> X = np.random.rand(H, W, N)
        >>> # Convert to RGB using PCA
        >>> rgb_image = pca_to_rgb(X, n_components=3)
        >>> print(rgb_image.shape)  # (256, 256, 3)
    """
    # Convert to torch tensor if numpy array
    if isinstance(image, np.ndarray):
        image_tensor = torch.from_numpy(image).float()
    elif isinstance(image, torch.Tensor):
        image_tensor = image.float()
    else:
        raise TypeError(f"Expected numpy array or torch.Tensor, got {type(image)}")

    # Validate input shape
    if len(image_tensor.shape) != 3:
        raise ValueError(f"Expected 3D image (H, W, N), got shape {image_tensor.shape}")

    H, W, N = image_tensor.shape

    if N < n_components:
        raise ValueError(
            f"Number of channels ({N}) must be >= n_components ({n_components})"
        )

    # Flatten spatial dimensions: (H, W, N) -> (N, H*W)
    X_flat = image_tensor.reshape(-1, N).T  # shape: N x (H*W)

    # Center the data (subtract mean)
    X_mean = X_flat.mean(dim=1, keepdim=True)
    X_centered = X_flat - X_mean

    # Compute covariance matrix: C = (X_centered @ X_centered.T) / (H*W - 1)
    # Shape: N x N
    C = (X_centered @ X_centered.T) / (H * W - 1)

    # Eigen decomposition (for symmetric covariance matrix)
    eigvals, eigvecs = torch.linalg.eigh(C)

    # Sort by descending eigenvalue
    idx = torch.argsort(eigvals, descending=True)

    # Get top n_components eigenvectors
    top_eigvecs = eigvecs[:, idx[:n_components]]  # shape: N x n_components
    top_eigvecs = top_eigvecs.T  # shape: n_components x N

    # Projection: Y = P @ X_centered
    # where P is the projection matrix (top_eigvecs)
    Y_flat = top_eigvecs @ X_centered  # shape: n_components x (H*W)

    # Reshape back to spatial dimensions: (n_components, H*W) -> (H, W, n_components)
    Y = Y_flat.T.reshape(H, W, n_components)

    # Normalize to [0, 1] range for visualization
    Y_min = Y.min()
    Y_max = Y.max()
    if Y_max > Y_min:
        Y_normalized = (Y - Y_min) / (Y_max - Y_min)
    else:
        Y_normalized = torch.zeros_like(Y)

    return Y_normalized
