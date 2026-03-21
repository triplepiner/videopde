"""Factory function for creating Navier-Stokes solvers."""

from __future__ import annotations

from videopde.utils.ns_solver import NavierStokesSolver


def get_solver(
    spatial_dim: int,
    Re: float,
    N_grid: int,
    **kwargs,
) -> NavierStokesSolver:
    """Create a Navier-Stokes solver for the given dimensionality.

    Args:
        spatial_dim: 2 for 2D or 3 for 3D.
        Re: Reynolds number.
        N_grid: Grid resolution per dimension (N×N for 2D, N×N×N for 3D).
        **kwargs: Additional solver arguments (e.g., domain_size, cfl_target).

    Returns:
        SpectralNSSolver for 2D or SpectralNSSolver3D for 3D.

    Raises:
        ValueError: If spatial_dim is not 2 or 3.
    """
    if spatial_dim == 2:
        from videopde.utils.ns_solver import SpectralNSSolver
        return SpectralNSSolver(Re=Re, N=N_grid, **kwargs)
    elif spatial_dim == 3:
        from videopde.utils.ns_solver_3d import SpectralNSSolver3D
        return SpectralNSSolver3D(Re=Re, N=N_grid, **kwargs)
    else:
        raise ValueError(f"spatial_dim must be 2 or 3, got {spatial_dim}")
