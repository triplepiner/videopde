"""Comparison metrics for PINN validation against observed data.

Quantifies how well the PINN (forward-solving the discovered PDE)
reproduces the observed velocity dynamics. Key metrics:
- Relative L2 error
- Pointwise error maps
- Correlation coefficient
- Energy spectrum comparison
"""

from __future__ import annotations

import torch
import numpy as np


def relative_l2_error(
    predicted: torch.Tensor,
    ground_truth: torch.Tensor,
) -> float:
    """Relative L2 error: ||pred - gt||_2 / ||gt||_2.

    Args:
        predicted: (...,) predicted values.
        ground_truth: (...,) ground-truth values.

    Returns:
        Scalar relative L2 error.
    """
    # TODO: return (pred - gt).norm() / (gt.norm() + 1e-8)
    raise NotImplementedError


def pointwise_error(
    predicted: torch.Tensor,
    ground_truth: torch.Tensor,
) -> torch.Tensor:
    """Pointwise absolute error map.

    Args:
        predicted: (*spatial, D) predicted velocity field.
        ground_truth: (*spatial, D) ground-truth velocity field.

    Returns:
        (*spatial,) magnitude of pointwise error.
    """
    # TODO: return (predicted - ground_truth).norm(dim=-1)
    raise NotImplementedError


def correlation_coefficient(
    predicted: torch.Tensor,
    ground_truth: torch.Tensor,
) -> float:
    """Pearson correlation between predicted and ground-truth fields.

    Args:
        predicted: (...,) predicted values (flattened).
        ground_truth: (...,) ground-truth values (flattened).

    Returns:
        Correlation coefficient in [-1, 1].
    """
    # TODO: Compute Pearson r:
    #   pred_flat = predicted.flatten() - predicted.mean()
    #   gt_flat = ground_truth.flatten() - ground_truth.mean()
    #   return (pred_flat @ gt_flat) / (pred_flat.norm() * gt_flat.norm() + 1e-8)
    raise NotImplementedError


def energy_spectrum(
    velocity_field: torch.Tensor,
    dx: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute kinetic energy spectrum E(k) via FFT.

    For 2D: E(k) = 0.5 * sum_{|k'|∈[k, k+dk)} |hat{u}(k')|^2

    Args:
        velocity_field: (*spatial, D) velocity field.
        dx: Grid spacing per dimension.

    Returns:
        wavenumbers: (K,) array of wavenumber magnitudes.
        spectrum: (K,) array of energy at each wavenumber.
    """
    # TODO: Implement energy spectrum:
    #   1. FFT each velocity component: U_hat = fft2(u) (or fftn for 3D)
    #   2. Compute power: P(k) = |U_hat(k)|^2
    #   3. Compute wavenumber magnitude: |k| = sqrt(kx^2 + ky^2)
    #   4. Bin into radial shells: E(|k|) = sum of P in each shell
    #   5. Return wavenumber bins and corresponding energy
    raise NotImplementedError


def validation_report(
    predicted: torch.Tensor,
    ground_truth: torch.Tensor,
    dx: tuple[float, ...],
) -> dict[str, float | np.ndarray]:
    """Generate a comprehensive validation report.

    Args:
        predicted: (T, *spatial, D) predicted velocity field sequence.
        ground_truth: (T, *spatial, D) ground-truth velocity field sequence.
        dx: Grid spacing per dimension.

    Returns:
        Dict with metrics: 'rel_l2', 'correlation', 'mean_pointwise_error',
        'energy_spectrum_error', etc.
    """
    # TODO: Compute all metrics and return as dict
    raise NotImplementedError
