"""Finite-difference derivative computation for gridded fields.

Computes spatial and temporal derivatives of velocity fields using
finite differences. Supports:
- Central differences (interior points)
- One-sided differences (boundaries) or periodic wrapping
- First and second order spatial derivatives
- First order temporal derivatives

Dimension-agnostic: works for 2D and 3D fields.
"""

from __future__ import annotations

import torch


def first_derivative(
    field: torch.Tensor,
    dx: float,
    dim: int,
    periodic: bool = True,
) -> torch.Tensor:
    """First spatial derivative via central finite differences.

    df/dx ≈ (f[i+1] - f[i-1]) / (2 * dx)

    Args:
        field: (..., *spatial) tensor. Derivative is taken along spatial dim.
        dx: Grid spacing in the specified dimension.
        dim: Spatial dimension index (0-indexed within spatial dims).
        periodic: Use periodic boundary conditions.

    Returns:
        Same shape as field, containing df/dx.
    """
    # TODO: Implement central differences:
    #   Use torch.roll for periodic BC, or one-sided differences at boundaries.
    #   df = (torch.roll(field, -1, dim) - torch.roll(field, 1, dim)) / (2 * dx)
    raise NotImplementedError


def second_derivative(
    field: torch.Tensor,
    dx: float,
    dim: int,
    periodic: bool = True,
) -> torch.Tensor:
    """Second spatial derivative via central finite differences.

    d²f/dx² ≈ (f[i+1] - 2*f[i] + f[i-1]) / dx²

    Args:
        field: (..., *spatial) tensor.
        dx: Grid spacing.
        dim: Spatial dimension index.
        periodic: Use periodic boundary conditions.

    Returns:
        Same shape as field, containing d²f/dx².
    """
    # TODO: d2f = (torch.roll(field, -1, dim) - 2*field + torch.roll(field, 1, dim)) / dx**2
    raise NotImplementedError


def laplacian(
    field: torch.Tensor,
    dx: tuple[float, ...],
    periodic: bool = True,
) -> torch.Tensor:
    """Laplacian: sum of second derivatives across all spatial dimensions.

    ∇²f = d²f/dx² + d²f/dy² [+ d²f/dz²]

    Args:
        field: (..., *spatial) tensor.
        dx: Grid spacing per spatial dimension.
        periodic: Use periodic boundary conditions.

    Returns:
        Same shape as field, containing ∇²f.
    """
    # TODO: Sum second_derivative over each spatial dimension
    raise NotImplementedError


def temporal_derivative(
    field_sequence: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """First temporal derivative via central finite differences.

    df/dt ≈ (f[t+1] - f[t-1]) / (2 * dt) for interior frames.
    Uses forward/backward differences at endpoints.

    Args:
        field_sequence: (T, *spatial) tensor with T time frames.
        dt: Time step between frames.

    Returns:
        (T, *spatial) temporal derivative (forward/backward at boundaries).
    """
    # TODO: Implement temporal derivative:
    #   Interior: central differences
    #   t=0: forward difference (f[1] - f[0]) / dt
    #   t=T-1: backward difference (f[T-1] - f[T-2]) / dt
    raise NotImplementedError


def compute_all_derivatives(
    velocity: torch.Tensor,
    dx: tuple[float, ...],
    dt: float,
    spatial_dim: int = 2,
    max_order: int = 2,
) -> dict[str, torch.Tensor]:
    """Compute all spatial and temporal derivatives needed for SINDy.

    Args:
        velocity: (T, *spatial, D) velocity field sequence.
        dx: Grid spacing per spatial dimension.
        dt: Temporal spacing.
        spatial_dim: Number of spatial dimensions.
        max_order: Maximum derivative order.

    Returns:
        Dict mapping names to (T, *spatial) tensors:
        For 2D: {'u_x', 'u_y', 'v_x', 'v_y', 'u_xx', 'u_xy', 'u_yy',
                  'v_xx', 'v_xy', 'v_yy', 'u_t', 'v_t'}
    """
    # TODO: Implement systematic derivative computation:
    #   component_names = ['u', 'v'] for 2D, ['u', 'v', 'w'] for 3D
    #   dim_names = ['x', 'y'] for 2D, ['x', 'y', 'z'] for 3D
    #   For each component, compute all derivatives up to max_order
    #   Name convention: 'u_xy' means d²u/(dx dy)
    raise NotImplementedError
