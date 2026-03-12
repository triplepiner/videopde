"""Grid utilities for dimension-agnostic spatial computations.

Provides:
    build_grid — create regular grids from domain bounds and resolution.
    regrid — interpolate a field onto a new grid via scipy RegularGridInterpolator.
    add_noise_to_field — add Gaussian noise scaled by field standard deviation.

All functions are dimension-agnostic: they infer spatial dimensionality from
the length of their tuple/list arguments.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def build_grid(
    domain_bounds: Sequence[tuple[float, float] | float],
    resolution: Sequence[int],
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Create a regular spatial grid.

    Args:
        domain_bounds: Per-dimension bounds. Each element is either:
            - (min, max) tuple specifying the range, or
            - a scalar L, interpreted as (0, L).
        resolution: Number of grid points per dimension, e.g. (64, 64).

    Returns:
        (coord_arrays, meshgrid_arrays) where:
            coord_arrays: tuple of D 1D arrays, one per dimension.
            meshgrid_arrays: tuple of D arrays each shaped (*resolution),
                created with indexing='ij'.

    Example:
        >>> coords, grids = build_grid(((0, 1), (0, 1)), (64, 64))
        >>> coords[0].shape  # (64,)
        >>> grids[0].shape   # (64, 64)
    """
    ndim = len(resolution)
    if len(domain_bounds) != ndim:
        raise ValueError(
            f"domain_bounds has {len(domain_bounds)} entries but resolution "
            f"has {ndim} — they must match."
        )

    coord_arrays: list[np.ndarray] = []
    for i in range(ndim):
        b = domain_bounds[i]
        if isinstance(b, (int, float)):
            lo, hi = 0.0, float(b)
        else:
            lo, hi = float(b[0]), float(b[1])
        # Cell-centered: half-dx offset so grid covers the domain uniformly
        dx = (hi - lo) / resolution[i]
        coord_arrays.append(np.linspace(lo + dx / 2, hi - dx / 2, resolution[i]))

    meshes = np.meshgrid(*coord_arrays, indexing="ij")
    return tuple(coord_arrays), tuple(meshes)


def regrid(
    field: np.ndarray,
    old_coords: Sequence[np.ndarray],
    new_coords: Sequence[np.ndarray],
    method: str = "linear",
) -> np.ndarray:
    """Interpolate a field from one grid to another.

    Uses scipy.interpolate.RegularGridInterpolator. The field's leading
    dimensions must match the old grid, and any trailing dimensions (e.g.
    vector components, time) are handled by looping over them.

    Args:
        field: (*old_spatial, ...) array. Leading dims must match old_coords lengths.
        old_coords: Tuple of 1D coordinate arrays for the source grid.
        new_coords: Tuple of 1D coordinate arrays for the target grid.
        method: Interpolation method ('linear', 'nearest', 'cubic' if scipy>=1.12).

    Returns:
        (*new_spatial, ...) interpolated field.
    """
    from scipy.interpolate import RegularGridInterpolator

    ndim = len(old_coords)
    old_shape = tuple(len(c) for c in old_coords)
    trailing_shape = field.shape[ndim:]

    # Build the new grid evaluation points: (*new_res,) → (G, ndim)
    new_meshes = np.meshgrid(*new_coords, indexing="ij")
    new_points = np.stack([m.ravel() for m in new_meshes], axis=-1)  # (G, ndim)
    new_shape = tuple(len(c) for c in new_coords)

    if len(trailing_shape) == 0:
        # Scalar field
        interp = RegularGridInterpolator(
            tuple(old_coords), field, method=method, bounds_error=False,
            fill_value=0.0,
        )
        return interp(new_points).reshape(new_shape)

    # Vectorial / multi-channel: loop over trailing dims
    flat_field = field.reshape(*old_shape, -1)
    n_trailing = flat_field.shape[-1]
    results = np.empty((new_points.shape[0], n_trailing))

    for k in range(n_trailing):
        interp = RegularGridInterpolator(
            tuple(old_coords), flat_field[..., k], method=method,
            bounds_error=False, fill_value=0.0,
        )
        results[:, k] = interp(new_points)

    return results.reshape(*new_shape, *trailing_shape)


def add_noise_to_field(
    field: np.ndarray,
    noise_level: float,
    seed: int | None = None,
) -> np.ndarray:
    """Add Gaussian noise scaled by the field's standard deviation.

    noise = noise_level * std(field) * N(0, 1)

    Args:
        field: Input array of any shape.
        noise_level: Fraction of field std to use as noise amplitude.
            0.0 = no noise, 0.1 = 10% noise, etc.
        seed: Optional random seed for reproducibility.

    Returns:
        Noisy field, same shape as input.
    """
    if noise_level <= 0.0:
        return field.copy()

    rng = np.random.default_rng(seed)
    sigma = noise_level * float(np.std(field))
    noise = rng.normal(0.0, sigma, size=field.shape)
    return field + noise
