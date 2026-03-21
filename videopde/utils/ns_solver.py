"""Spectral Navier-Stokes solver for generating synthetic data.

Solves the 2D incompressible Navier-Stokes equations in vorticity-streamfunction
formulation on a periodic domain [0, L]²:

    ∂ω/∂t + u·∇ω = ν∇²ω        (vorticity transport)
    ∇²ψ = -ω                     (streamfunction Poisson)
    u = ∂ψ/∂y,  v = -∂ψ/∂x      (velocity recovery)

Numerical method:
    - Pseudospectral (FFT) for spatial derivatives
    - RK4 (classical 4th-order Runge-Kutta) for time integration
    - 2/3 dealiasing rule for nonlinear terms
    - CFL-based adaptive timestep with diffusive stability cap

The abstract base class NavierStokesSolver defines the interface so that
a 3D solver (vorticity vector, 3D FFT) can be swapped in later without
changing downstream code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np


class NavierStokesSolver(ABC):
    """Abstract interface for Navier-Stokes solvers.

    Subclasses implement solve(), returning a dict of snapshot arrays.
    The interface is dimension-agnostic: 2D solvers return (Nx, Ny, T)
    arrays; a future 3D solver would return (Nx, Ny, Nz, T).
    """

    @abstractmethod
    def solve(
        self,
        T_final: float,
        N_snapshots: int,
        **kwargs,
    ) -> dict[str, np.ndarray]:
        """Run simulation and return snapshots.

        Args:
            T_final: End time of simulation.
            N_snapshots: Number of evenly-spaced snapshots to save
                         (including t=0 and t=T_final).

        Returns:
            Dict with standardized keys:
                'velocity_components': list of D arrays, each (*spatial, N_snapshots)
                'coordinates':         list of D 1D coordinate arrays
                'time':                1D time array of length N_snapshots
                'spatial_dim':         int (2 or 3)
                'Re':                  float, Reynolds number
                'nu':                  float, kinematic viscosity
                'omega':               vorticity, shape (*spatial, N_snapshots)
                'diagnostics':         dict with solver metadata
        """
        ...


class SpectralNSSolver(NavierStokesSolver):
    """2D pseudospectral Navier-Stokes solver on a periodic square domain.

    Uses the vorticity-streamfunction formulation with FFT-based spatial
    operators, RK4 time integration, 2/3 dealiasing, and adaptive CFL
    timestepping.

    Velocity fields are divergence-free by construction (derived from a
    streamfunction), so incompressibility is satisfied to machine precision.
    """

    def __init__(
        self,
        Re: float = 100.0,
        N: int = 128,
        domain_size: float = 2 * np.pi,
        cfl_target: float = 0.5,
    ) -> None:
        """
        Args:
            Re: Reynolds number. Kinematic viscosity ν = 1/Re.
            N: Grid resolution (N×N uniform grid).
            domain_size: Physical side length of the square domain (default 2π).
            cfl_target: Target CFL number for adaptive timestepping.
        """
        self.Re = Re
        self.nu = 1.0 / Re
        self.N = N
        self.L = domain_size
        self.dx = domain_size / N
        self.cfl_target = cfl_target

        # --- Physical grid (cell-centered, periodic) ---
        self.x = np.linspace(0, self.L, N, endpoint=False)
        self.y = np.linspace(0, self.L, N, endpoint=False)
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="ij")

        # --- Spectral wavenumbers ---
        # Integer wavenumbers for domain [0, L) with N points:
        #   k = 0, 1, ..., N/2-1, -N/2, ..., -1
        k = np.fft.fftfreq(N, d=1.0 / N)
        self.kx, self.ky = np.meshgrid(k, k, indexing="ij")
        self.k_sq = self.kx**2 + self.ky**2

        # --- Inverse Laplacian for streamfunction solve ---
        # ∇²ψ = -ω  →  ψ_hat = ω_hat / k²  (k=0 mode set to zero)
        self.inv_lap = np.zeros_like(self.k_sq)
        nonzero = self.k_sq > 0
        self.inv_lap[nonzero] = 1.0 / self.k_sq[nonzero]

        # --- 2/3 dealiasing mask ---
        # Zero out Fourier modes with |k| > N/3 before computing
        # nonlinear products to prevent aliasing errors.
        kmax = N // 3
        mask_1d = np.abs(k) <= kmax
        self.dealias = mask_1d[:, None] & mask_1d[None, :]

        # --- Adaptive timestep safety cap (diffusive CFL for RK4) ---
        # RK4 stability for pure diffusion: dt * ν * k²_max ≲ 2.8
        k_sq_max = 2 * (N // 2) ** 2  # worst case: diagonal wavenumber
        self.dt_max = 2.5 / (self.nu * k_sq_max + 1e-10)

    # ------------------------------------------------------------------
    # Initial conditions
    # ------------------------------------------------------------------

    def taylor_green_vorticity(self) -> np.ndarray:
        """Taylor-Green vortex initial vorticity: ω(x,y,0) = 2cos(x)cos(y).

        Corresponding velocity:
            u = -cos(x)sin(y),  v = sin(x)cos(y)

        The nonlinear advection term vanishes for this single-mode field,
        so the exact solution is pure diffusive decay:
            ω(x,y,t) = 2cos(x)cos(y) exp(-2νt)

        Returns:
            (N, N) vorticity array.
        """
        return 2.0 * np.cos(self.X) * np.cos(self.Y)

    def multimode_vorticity(self) -> np.ndarray:
        """Multi-mode initial vorticity with non-trivial advection.

        Uses superposition of Fourier modes so that u·∇ω ≠ 0,
        breaking the collinearity that makes single-mode Taylor-Green
        degenerate for SINDy discovery.

        Returns:
            (N, N) vorticity array.
        """
        X, Y = self.X, self.Y
        return (
            2.0 * np.cos(X) * np.cos(Y)
            + 0.8 * np.cos(2 * X) * np.sin(3 * Y)
            - 0.5 * np.sin(X) * np.cos(2 * Y)
            + 0.3 * np.sin(3 * X) * np.sin(Y)
        )

    # ------------------------------------------------------------------
    # Spectral operators
    # ------------------------------------------------------------------

    def _compute_velocity(self, omega_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Recover velocity from vorticity via the streamfunction.

        ψ_hat = ω_hat / k²,  u = ∂ψ/∂y,  v = -∂ψ/∂x

        Args:
            omega_hat: (N, N) complex, vorticity in Fourier space.

        Returns:
            (u, v): velocity components in physical space, each (N, N) real.
        """
        psi_hat = omega_hat * self.inv_lap
        u = np.fft.ifft2(1j * self.ky * psi_hat).real
        v = np.fft.ifft2(-1j * self.kx * psi_hat).real
        return u, v

    def _rhs(self, omega_hat: np.ndarray) -> np.ndarray:
        """Compute RHS of the vorticity equation in Fourier space.

        d(ω_hat)/dt = -FFT(u·∇ω) - ν k² ω_hat

        Nonlinear advection is computed in physical space with 2/3 dealiasing.
        Diffusion is applied directly in Fourier space (no dealiasing needed).

        Args:
            omega_hat: (N, N) complex, vorticity in Fourier space.

        Returns:
            (N, N) complex, time derivative of vorticity in Fourier space.
        """
        # --- Nonlinear term (dealiased) ---
        omega_hat_d = omega_hat * self.dealias
        psi_hat_d = omega_hat_d * self.inv_lap

        # Velocity from dealiased vorticity
        u = np.fft.ifft2(1j * self.ky * psi_hat_d).real
        v = np.fft.ifft2(-1j * self.kx * psi_hat_d).real

        # Vorticity gradients from dealiased vorticity
        omega_x = np.fft.ifft2(1j * self.kx * omega_hat_d).real
        omega_y = np.fft.ifft2(1j * self.ky * omega_hat_d).real

        # Advection in physical space, then back to Fourier
        nl_hat = np.fft.fft2(u * omega_x + v * omega_y)

        # --- Linear diffusion (full spectrum) ---
        diff_hat = -self.nu * self.k_sq * omega_hat

        return -nl_hat + diff_hat

    # ------------------------------------------------------------------
    # Time integration
    # ------------------------------------------------------------------

    def _adaptive_dt(self, u: np.ndarray, v: np.ndarray) -> float:
        """Compute adaptive timestep from CFL condition.

        dt = cfl_target * dx / max(|velocity|), capped by diffusive limit.

        Args:
            u, v: Velocity fields in physical space.

        Returns:
            Timestep (seconds).
        """
        speed = np.sqrt(u**2 + v**2)
        U_max = float(speed.max())
        if U_max < 1e-10:
            return self.dt_max
        dt = self.cfl_target * self.dx / U_max
        return min(dt, self.dt_max)

    def _rk4_step(self, omega_hat: np.ndarray, dt: float) -> np.ndarray:
        """Advance one RK4 step in Fourier space.

        Args:
            omega_hat: Current vorticity (Fourier).
            dt: Timestep.

        Returns:
            Updated omega_hat after one RK4 step.
        """
        k1 = self._rhs(omega_hat)
        k2 = self._rhs(omega_hat + 0.5 * dt * k1)
        k3 = self._rhs(omega_hat + 0.5 * dt * k2)
        k4 = self._rhs(omega_hat + dt * k3)
        return omega_hat + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    # ------------------------------------------------------------------
    # Main solver
    # ------------------------------------------------------------------

    def solve(
        self,
        T_final: float,
        N_snapshots: int,
        initial_condition: np.ndarray | Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        verbose: bool = False,
    ) -> dict[str, np.ndarray]:
        """Run full simulation with adaptive timestepping.

        Args:
            T_final: End time.
            N_snapshots: Number of evenly-spaced snapshots (including t=0).
            initial_condition: Initial vorticity field (N, N), or a callable
                (X, Y) -> omega. Defaults to Taylor-Green vortex.
            verbose: Print progress.

        Returns:
            Dict with standardized keys:
                'velocity_components': [u(N,N,T), v(N,N,T)]
                'coordinates':         [x(N,), y(N,)]
                'time':                (N_snapshots,)
                'spatial_dim':         2
                'Re':                  Reynolds number
                'nu':                  kinematic viscosity
                'omega':               (N, N, N_snapshots) vorticity
                'diagnostics':         dict with 'dt_history', 'cfl_history', 'energy'
        """
        N = self.N

        # --- Initial condition ---
        if initial_condition is None:
            omega0 = self.taylor_green_vorticity()
        elif callable(initial_condition):
            omega0 = initial_condition(self.X, self.Y)
        else:
            omega0 = np.asarray(initial_condition, dtype=np.float64)

        omega_hat = np.fft.fft2(omega0)

        # --- Snapshot times ---
        t_save = np.linspace(0, T_final, N_snapshots)

        # --- Allocate output arrays ---
        u_save = np.empty((N, N, N_snapshots))
        v_save = np.empty((N, N, N_snapshots))
        omega_save = np.empty((N, N, N_snapshots))

        # --- Save initial state ---
        u, v = self._compute_velocity(omega_hat)
        u_save[:, :, 0] = u
        v_save[:, :, 0] = v
        omega_save[:, :, 0] = omega0

        # --- Diagnostics ---
        dt_history: list[float] = []
        cfl_history: list[float] = []
        energy: list[float] = [self.kinetic_energy(u, v)]

        # --- Time-stepping loop ---
        t = 0.0
        save_idx = 1
        step_count = 0

        while save_idx < N_snapshots:
            # Velocity for CFL
            u, v = self._compute_velocity(omega_hat)
            dt = self._adaptive_dt(u, v)

            # Don't overshoot the next save time
            t_next_save = t_save[save_idx]
            if t + dt >= t_next_save - 1e-14:
                dt = t_next_save - t

            # RK4 step
            omega_hat = self._rk4_step(omega_hat, dt)
            t += dt
            step_count += 1

            # Track diagnostics
            U_max = float(np.sqrt(u**2 + v**2).max())
            dt_history.append(dt)
            cfl_history.append(U_max * dt / self.dx if self.dx > 0 else 0.0)

            # Save snapshot if we've reached the next save time
            if t >= t_next_save - 1e-14:
                u, v = self._compute_velocity(omega_hat)
                omega_phys = np.fft.ifft2(omega_hat).real
                u_save[:, :, save_idx] = u
                v_save[:, :, save_idx] = v
                omega_save[:, :, save_idx] = omega_phys
                energy.append(self.kinetic_energy(u, v))

                if verbose:
                    print(
                        f"  snapshot {save_idx}/{N_snapshots - 1}  "
                        f"t={t:.4f}/{T_final:.1f}  "
                        f"dt={dt:.2e}  "
                        f"|u|_max={U_max:.4f}  "
                        f"E={energy[-1]:.6f}  "
                        f"steps={step_count}"
                    )
                save_idx += 1

        return {
            "velocity_components": [u_save, v_save],
            "coordinates": [self.x, self.y],
            "time": t_save,
            "spatial_dim": 2,
            "Re": self.Re,
            "nu": self.nu,
            "omega": omega_save,
            "diagnostics": {
                "dt_history": np.array(dt_history),
                "cfl_history": np.array(cfl_history),
                "energy": np.array(energy),
                "total_steps": step_count,
            },
        }

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def kinetic_energy(self, u: np.ndarray, v: np.ndarray) -> float:
        """Total kinetic energy: E = 0.5 ∫∫ (u² + v²) dx dy.

        Args:
            u, v: Velocity fields (N, N).

        Returns:
            Scalar kinetic energy.
        """
        return 0.5 * float(np.sum(u**2 + v**2)) * self.dx**2

    def max_divergence(self, u: np.ndarray, v: np.ndarray) -> float:
        """Max pointwise divergence (should be ~machine eps for streamfunction velocity).

        Args:
            u, v: Velocity fields (N, N).

        Returns:
            max|∂u/∂x + ∂v/∂y| computed spectrally.
        """
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)
        div_hat = 1j * self.kx * u_hat + 1j * self.ky * v_hat
        div = np.fft.ifft2(div_hat).real
        return float(np.abs(div).max())
