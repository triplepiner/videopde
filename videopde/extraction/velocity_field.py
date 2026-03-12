"""Velocity field extraction from Gaussian representations.

Converts the Lagrangian (per-Gaussian) motion representation into an
Eulerian (grid-based) velocity field by splatting Gaussian velocities
onto a regular spatial grid using kernel density estimation.

The velocity at grid point x is:
    v(x) = sum_i w_i(x) * v_i / sum_i w_i(x)
where:
    w_i(x) = exp(-||x - mu_i||^2 / (2 * sigma^2))
    v_i = d(mu_i)/dt  (temporal derivative of Gaussian center)

Dimension-agnostic: works for 2D and 3D grids based on config.spatial_dim.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from videopde.config import PipelineConfig


class VelocityExtractor:
    """Extracts gridded velocity fields from Gaussian trajectories.

    Given a sequence of deformed Gaussian parameters over time, computes
    per-Gaussian velocities via finite differences and splats them onto
    a regular Eulerian grid.
    """

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.spatial_dim = config.data.spatial_dim
        self.grid_resolution = config.data.grid_resolution
        self.domain_size = config.data.domain_size

        # TODO: Precompute grid coordinates:
        #   For 2D: meshgrid of (H, W) covering domain_size
        #   For 3D: meshgrid of (D, H, W) covering domain_size
        #   Store as (prod(grid_resolution), spatial_dim) tensor

    def compute_gaussian_velocities(
        self,
        means_t0: torch.Tensor,
        means_t1: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        """Compute per-Gaussian velocities via finite differences.

        Args:
            means_t0: (N, D) Gaussian centers at time t.
            means_t1: (N, D) Gaussian centers at time t + dt.
            dt: Time step between frames.

        Returns:
            (N, D) velocity vectors for each Gaussian.
        """
        # TODO: v_i = (means_t1 - means_t0) / dt
        # For higher accuracy, consider central differences using t-1 and t+1
        raise NotImplementedError

    def splat_to_grid(
        self,
        means: torch.Tensor,
        velocities: torch.Tensor,
        sigma: float | None = None,
    ) -> torch.Tensor:
        """Splat per-Gaussian velocities onto a regular grid via KDE.

        Args:
            means: (N, D) Gaussian centers (D = spatial_dim).
            velocities: (N, D) per-Gaussian velocity vectors.
            sigma: Kernel bandwidth. Defaults to config.extraction.sigma.

        Returns:
            (*grid_resolution, D) gridded velocity field.
        """
        # TODO: Implement Nadaraya-Watson kernel regression:
        #   For each grid point x_j:
        #       weights_i = exp(-||x_j - mu_i||^2 / (2*sigma^2))
        #       v(x_j) = sum_i(weights_i * v_i) / (sum_i(weights_i) + eps)
        #
        #   Efficient implementation:
        #   1. Use batched distance computation
        #   2. For large grids, process in spatial chunks to manage memory
        #   3. Handle dimension-agnostically via spatial_dim
        raise NotImplementedError

    def extract(
        self,
        means_sequence: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        """Extract velocity fields over a full temporal sequence.

        Args:
            means_sequence: (T, N, D) Gaussian centers over time.
            dt: Time step between frames.

        Returns:
            (T-1, *grid_resolution, D) gridded velocity field sequence.
        """
        # TODO: Implement full extraction:
        #   for t in range(T-1):
        #       v_gaussians = compute_gaussian_velocities(means[t], means[t+1], dt)
        #       v_grid[t] = splat_to_grid(means[t], v_gaussians)
        #   return v_grid
        raise NotImplementedError
