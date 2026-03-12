"""Grid utilities for dimension-agnostic spatial computations.

Provides helper functions for creating and manipulating regular grids
in arbitrary spatial dimensions. All functions respect spatial_dim from config.
"""

from __future__ import annotations

import torch
import numpy as np


def make_grid(
    resolution: tuple[int, ...],
    domain_size: tuple[float, ...],
    device: str = "cpu",
) -> torch.Tensor:
    """Create a regular spatial grid.

    Args:
        resolution: Grid points per dimension, e.g., (128, 128) for 2D.
        domain_size: Physical domain extent per dimension, e.g., (1.0, 1.0).
        device: Torch device.

    Returns:
        (prod(resolution), D) coordinate tensor where D = len(resolution).
    """
    # TODO: Implement grid creation:
    #   1. For each dimension: linspace(0, domain_size[i], resolution[i])
    #   2. meshgrid with indexing='ij'
    #   3. Stack and reshape to (prod(resolution), D)
    raise NotImplementedError


def make_spacetime_grid(
    resolution: tuple[int, ...],
    domain_size: tuple[float, ...],
    num_time_steps: int,
    dt: float,
    device: str = "cpu",
) -> torch.Tensor:
    """Create a spatiotemporal grid for PINN training.

    Args:
        resolution: Spatial grid resolution.
        domain_size: Physical domain size.
        num_time_steps: Number of temporal points.
        dt: Time step.
        device: Torch device.

    Returns:
        (num_time_steps * prod(resolution), D+1) coordinate tensor.
        Last column is time.
    """
    # TODO: Combine spatial grid with temporal linspace
    raise NotImplementedError


def grid_to_field(
    values: torch.Tensor,
    resolution: tuple[int, ...],
) -> torch.Tensor:
    """Reshape flat grid values to spatial field shape.

    Args:
        values: (prod(resolution), C) values at grid points.
        resolution: Spatial resolution tuple.

    Returns:
        (*resolution, C) field tensor.
    """
    # TODO: return values.reshape(*resolution, -1)
    raise NotImplementedError


def field_to_grid(field: torch.Tensor) -> torch.Tensor:
    """Reshape spatial field to flat grid format.

    Args:
        field: (*spatial, C) field tensor.

    Returns:
        (prod(spatial), C) flat tensor.
    """
    # TODO: return field.reshape(-1, field.shape[-1])
    raise NotImplementedError


def compute_dx(
    resolution: tuple[int, ...],
    domain_size: tuple[float, ...],
) -> tuple[float, ...]:
    """Compute grid spacing from resolution and domain size.

    Args:
        resolution: Grid points per dimension.
        domain_size: Physical domain size per dimension.

    Returns:
        Tuple of grid spacings (dx, dy, [dz]).
    """
    # TODO: return tuple(L / N for L, N in zip(domain_size, resolution))
    raise NotImplementedError
