"""Navier-Stokes numerical solver for generating synthetic data.

Solves the 2D incompressible Navier-Stokes equations:
    du/dt + (u·∇)u = -∇p/ρ + ν∇²u
    ∇·u = 0

using a projection method (Chorin's splitting):
1. Advection-diffusion step (explicit or semi-implicit)
2. Pressure Poisson solve for divergence-free projection
3. Velocity correction

Boundary conditions: periodic (default) or Dirichlet.
"""

from __future__ import annotations

from typing import Literal

import numpy as np


class NavierStokesSolver:
    """2D incompressible Navier-Stokes solver via projection method.

    Generates ground-truth velocity and pressure fields for synthetic
    benchmark experiments.
    """

    def __init__(
        self,
        resolution: tuple[int, int] = (128, 128),
        domain_size: tuple[float, float] = (1.0, 1.0),
        reynolds_number: float = 100.0,
        dt: float = 0.01,
        bc_type: Literal["periodic", "dirichlet"] = "periodic",
    ) -> None:
        """
        Args:
            resolution: (Ny, Nx) grid resolution.
            domain_size: (Ly, Lx) physical domain size.
            reynolds_number: Reynolds number Re = U*L/nu.
            dt: Time step.
            bc_type: Boundary condition type.
        """
        self.resolution = resolution
        self.domain_size = domain_size
        self.reynolds_number = reynolds_number
        self.nu = 1.0 / reynolds_number  # kinematic viscosity
        self.dt = dt
        self.bc_type = bc_type

        self.dx = domain_size[1] / resolution[1]
        self.dy = domain_size[0] / resolution[0]

        # TODO: Initialize grid coordinates and FFT wavenumbers (for spectral pressure solve)
        # TODO: Preallocate velocity/pressure arrays

    def initialize_taylor_green(self) -> tuple[np.ndarray, np.ndarray]:
        """Initialize with Taylor-Green vortex (has analytical solution).

        u(x, y, 0) = sin(2πx) * cos(2πy)
        v(x, y, 0) = -cos(2πx) * sin(2πy)

        Returns:
            (u, v): Initial velocity fields, each (Ny, Nx).
        """
        # TODO: Compute Taylor-Green initial condition on the grid
        raise NotImplementedError

    def initialize_random_vortices(
        self, num_vortices: int = 4, seed: int = 42
    ) -> tuple[np.ndarray, np.ndarray]:
        """Initialize with superposition of Gaussian vortices.

        Args:
            num_vortices: Number of vortices to place.
            seed: Random seed for vortex placement.

        Returns:
            (u, v): Initial velocity fields, each (Ny, Nx).
        """
        # TODO: Place Gaussian vortices at random locations:
        #   omega(x, y) = sum_i Gamma_i * exp(-|(x,y) - (x_i, y_i)|^2 / sigma_i^2)
        #   Recover (u, v) from vorticity via stream function:
        #       nabla^2 psi = -omega
        #       u = dpsi/dy, v = -dpsi/dx
        raise NotImplementedError

    def _advection_diffusion_step(
        self, u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute intermediate velocity (without pressure).

        u* = u^n + dt * (-advection + nu * diffusion)

        Args:
            u, v: Current velocity fields (Ny, Nx).

        Returns:
            (u_star, v_star): Intermediate velocity fields.
        """
        # TODO: Implement advection via upwind or central differences:
        #   advection_u = u * du/dx + v * du/dy
        #   diffusion_u = nu * (d2u/dx2 + d2u/dy2)
        #   u_star = u + dt * (-advection_u + diffusion_u)
        raise NotImplementedError

    def _pressure_projection(
        self, u_star: np.ndarray, v_star: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project intermediate velocity to be divergence-free.

        Solve: nabla^2 p = (1/dt) * div(u*)
        Then: u^{n+1} = u* - dt * grad(p)

        Args:
            u_star, v_star: Intermediate velocity fields.

        Returns:
            (u_new, v_new, pressure): Corrected velocity and pressure.
        """
        # TODO: Implement pressure Poisson solve:
        #   For periodic BC, use FFT-based solver:
        #       1. Compute divergence: div = du*/dx + dv*/dy
        #       2. FFT: div_hat = fft2(div)
        #       3. Solve in Fourier space: p_hat = div_hat / (kx^2 + ky^2) (skip k=0)
        #       4. p = ifft2(p_hat).real
        #       5. u_new = u_star - dt * dp/dx
        #       6. v_new = v_star - dt * dp/dy
        raise NotImplementedError

    def step(
        self, u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Advance one time step.

        Args:
            u, v: Current velocity fields.

        Returns:
            (u_new, v_new, pressure): Updated fields.
        """
        # TODO: u_star, v_star = self._advection_diffusion_step(u, v)
        #       return self._pressure_projection(u_star, v_star)
        raise NotImplementedError

    def solve(
        self,
        u0: np.ndarray,
        v0: np.ndarray,
        num_steps: int = 200,
        save_every: int = 1,
    ) -> dict[str, np.ndarray]:
        """Run full simulation.

        Args:
            u0, v0: Initial velocity fields (Ny, Nx).
            num_steps: Total number of time steps.
            save_every: Save every N steps.

        Returns:
            Dict with 'u' (T, Ny, Nx), 'v' (T, Ny, Nx), 'p' (T, Ny, Nx),
            't' (T,) arrays.
        """
        # TODO: Time-stepping loop calling self.step(), collecting snapshots
        raise NotImplementedError
