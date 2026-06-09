"""1D viscous Burgers pseudospectral solver for synthetic data generation.

Solves the 1D viscous Burgers equation on the periodic domain [0, 2π]:

    ∂u/∂t + u·∂u/∂x = ν·∂²u/∂x²

Numerical method:
    - Pseudospectral (FFT) for spatial derivatives.
    - 2/3 dealiasing on the nonlinear product before transforming back.
    - Classical RK4 for time integration.
    - CFL-based adaptive timestep with a diffusive stability cap.

The output dictionary uses the same standardized keys as
``SpectralNSSolver`` so downstream tooling (library, SINDy, validation)
can consume Burgers data without changes.

This file is fully standalone — no other VideoPDE module is modified or
required for the solver itself.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


class SpectralBurgersSolver:
    """1D pseudospectral viscous Burgers solver on a periodic domain.

    Args:
        Re: Reynolds-like number. Kinematic viscosity ν = 1/Re.
        nu: If given, overrides Re (ν = nu, Re = 1/ν).
        N: Number of grid points.
        domain_size: Physical length of the domain (default 2π).
        cfl_target: Target CFL number for adaptive timestepping.
    """

    def __init__(
        self,
        Re: float | None = 100.0,
        nu: float | None = None,
        N: int = 256,
        domain_size: float = 2 * np.pi,
        cfl_target: float = 0.5,
    ) -> None:
        if nu is not None:
            self.nu = float(nu)
            self.Re = 1.0 / self.nu
        else:
            if Re is None:
                raise ValueError("Provide either Re or nu.")
            self.Re = float(Re)
            self.nu = 1.0 / self.Re

        self.N = int(N)
        self.L = float(domain_size)
        self.dx = self.L / self.N
        self.cfl_target = float(cfl_target)

        # --- Physical grid (cell-centered, periodic) ---
        self.x = np.linspace(0.0, self.L, self.N, endpoint=False)

        # --- Spectral wavenumbers (integer wavenumbers for [0, 2π) periodicity) ---
        # np.fft.fftfreq with d = 1/N gives integer wavenumbers when L = 2π.
        # For general L, the physical wavenumber is 2π·k_int/L.
        k_int = np.fft.fftfreq(self.N, d=1.0 / self.N)
        self.k = 2.0 * np.pi * k_int / self.L  # physical wavenumber
        self.k_sq = self.k**2

        # --- 2/3 dealiasing mask ---
        kmax = self.N // 3
        self.dealias = (np.abs(k_int) <= kmax).astype(np.float64)

        # --- Diffusive stability cap for RK4 (dt · ν · k²_max ≲ 2.8) ---
        k_sq_max = float(self.k_sq.max())
        self.dt_max = 2.5 / (self.nu * k_sq_max + 1e-12)

    # ------------------------------------------------------------------
    # Initial conditions
    # ------------------------------------------------------------------

    def multimode_ic(self) -> np.ndarray:
        """Multi-mode initial condition:  u0(x) = sin(x) + 0.5 sin(2x) + 0.3 cos(3x).

        Non-trivial advection — guarantees u·∂u/∂x is informative for SINDy.
        """
        x = self.x
        return np.sin(x) + 0.5 * np.sin(2.0 * x) + 0.3 * np.cos(3.0 * x)

    def sin_ic(self) -> np.ndarray:
        """Single-mode sin(x) initial condition (classical shock-forming case)."""
        return np.sin(self.x)

    # ------------------------------------------------------------------
    # Spectral RHS
    # ------------------------------------------------------------------

    def _rhs(self, u_hat: np.ndarray) -> np.ndarray:
        """RHS of û_t = -FFT(u · u_x) - ν k² û with 2/3 dealiasing.

        Args:
            u_hat: Spectral representation of u, shape (N,) complex.

        Returns:
            Time derivative in Fourier space, shape (N,) complex.
        """
        # Dealias inputs before forming products
        u_hat_d = u_hat * self.dealias
        u = np.fft.ifft(u_hat_d).real
        u_x = np.fft.ifft(1j * self.k * u_hat_d).real

        # Nonlinear advection in physical space
        nl_hat = np.fft.fft(u * u_x) * self.dealias

        # Linear diffusion (no dealiasing needed)
        diff_hat = -self.nu * self.k_sq * u_hat

        return -nl_hat + diff_hat

    # ------------------------------------------------------------------
    # Time integration
    # ------------------------------------------------------------------

    def _adaptive_dt(self, u: np.ndarray) -> float:
        """Adaptive timestep from CFL = u_max·dt/dx ≤ cfl_target, capped by diffusion."""
        U_max = float(np.abs(u).max())
        if U_max < 1e-12:
            return self.dt_max
        return min(self.cfl_target * self.dx / U_max, self.dt_max)

    def _rk4_step(self, u_hat: np.ndarray, dt: float) -> np.ndarray:
        k1 = self._rhs(u_hat)
        k2 = self._rhs(u_hat + 0.5 * dt * k1)
        k3 = self._rhs(u_hat + 0.5 * dt * k2)
        k4 = self._rhs(u_hat + dt * k3)
        return u_hat + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    # ------------------------------------------------------------------
    # Main entry
    # ------------------------------------------------------------------

    def solve(
        self,
        T_final: float,
        N_snapshots: int,
        initial_condition: np.ndarray | Callable[[np.ndarray], np.ndarray] | None = None,
        verbose: bool = False,
    ) -> dict:
        """Run the simulation.

        Args:
            T_final: End time.
            N_snapshots: Number of evenly-spaced snapshots, including t=0.
            initial_condition: Either an (N,) array, a callable x -> u, or None
                (defaults to ``multimode_ic``).
            verbose: Print per-snapshot progress.

        Returns:
            Dict with standardized keys:
                'velocity_components': [u(N, T)]   # list of length 1 (D = 1)
                'velocity':            (N, T, 1)   # explicit (*spatial, T, D)
                'coordinates':         [x(N,)]
                'time':                (N_snapshots,)
                'spatial_dim':         1
                'Re':                  float
                'nu':                  float
                'diagnostics':         dict with dt_history, cfl_history, energy
        """
        N = self.N

        # --- Initial condition ---
        if initial_condition is None:
            u0 = self.multimode_ic()
        elif callable(initial_condition):
            u0 = initial_condition(self.x)
        else:
            u0 = np.asarray(initial_condition, dtype=np.float64)
        if u0.shape != (N,):
            raise ValueError(f"Initial condition must have shape ({N},), got {u0.shape}")

        u_hat = np.fft.fft(u0)

        # --- Output arrays ---
        t_save = np.linspace(0.0, T_final, N_snapshots)
        u_save = np.empty((N, N_snapshots))
        u_save[:, 0] = u0

        # --- Diagnostics ---
        dt_history: list[float] = []
        cfl_history: list[float] = []
        energy: list[float] = [0.5 * float(np.sum(u0**2)) * self.dx]

        # --- Time loop ---
        t = 0.0
        save_idx = 1
        step_count = 0

        while save_idx < N_snapshots:
            u_phys = np.fft.ifft(u_hat).real
            dt = self._adaptive_dt(u_phys)

            t_next = t_save[save_idx]
            if t + dt >= t_next - 1e-14:
                dt = t_next - t

            u_hat = self._rk4_step(u_hat, dt)
            t += dt
            step_count += 1

            U_max = float(np.abs(u_phys).max())
            dt_history.append(dt)
            cfl_history.append(U_max * dt / self.dx if self.dx > 0 else 0.0)

            if t >= t_next - 1e-14:
                u_phys = np.fft.ifft(u_hat).real
                u_save[:, save_idx] = u_phys
                energy.append(0.5 * float(np.sum(u_phys**2)) * self.dx)
                if verbose:
                    print(
                        f"  snapshot {save_idx}/{N_snapshots - 1}  t={t:.4f}/{T_final:.2f}"
                        f"  dt={dt:.2e}  |u|_max={U_max:.4f}  E={energy[-1]:.5f}"
                        f"  steps={step_count}"
                    )
                save_idx += 1

        # Standardized dictionary (matches NS solver conventions, D = 1)
        velocity = u_save[..., None]  # (N, T, 1)
        return {
            "velocity_components": [u_save],
            "velocity": velocity,
            "coordinates": [self.x],
            "time": t_save,
            "spatial_dim": 1,
            "Re": self.Re,
            "nu": self.nu,
            "diagnostics": {
                "dt_history": np.array(dt_history),
                "cfl_history": np.array(cfl_history),
                "energy": np.array(energy),
                "total_steps": step_count,
            },
        }
