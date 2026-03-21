"""3D Spectral Navier-Stokes solver for generating synthetic data.

Solves the 3D incompressible Navier-Stokes equations in velocity-pressure
formulation on a periodic domain [0, 2π]³ using Fourier-space Leray projection:

    ∂u/∂t + (u·∇)u = -∇p + ν∇²u
    ∇·u = 0

Numerical method:
    - Pseudospectral (3D FFT) for spatial derivatives
    - Leray projection to enforce divergence-free constraint
    - RK4 (classical 4th-order Runge-Kutta) for time integration
    - 2/3 dealiasing rule in all three dimensions
    - CFL-based adaptive timestep with diffusive stability cap
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from videopde.utils.ns_solver import NavierStokesSolver


class SpectralNSSolver3D(NavierStokesSolver):
    """3D pseudospectral Navier-Stokes solver on a periodic cubic domain.

    Uses the velocity-pressure formulation with Fourier-space Leray projection
    to maintain the divergence-free constraint. The pressure is never computed
    explicitly; instead, the Leray projector removes the gradient component
    from the RHS at each timestep.
    """

    def __init__(
        self,
        Re: float = 100.0,
        N: int = 64,
        domain_size: float = 2 * np.pi,
        cfl_target: float = 0.5,
    ) -> None:
        """
        Args:
            Re: Reynolds number. Kinematic viscosity ν = 1/Re.
            N: Grid resolution (N×N×N uniform grid).
            domain_size: Physical side length of the cubic domain (default 2π).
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
        self.z = np.linspace(0, self.L, N, endpoint=False)
        self.X, self.Y, self.Z = np.meshgrid(
            self.x, self.y, self.z, indexing="ij"
        )

        # --- Spectral wavenumbers ---
        k = np.fft.fftfreq(N, d=1.0 / N)
        self.kx, self.ky, self.kz = np.meshgrid(k, k, k, indexing="ij")
        self.k_sq = self.kx**2 + self.ky**2 + self.kz**2

        # --- Inverse |k|² for Leray projection (k=0 set to zero) ---
        self.inv_k_sq = np.zeros_like(self.k_sq)
        nonzero = self.k_sq > 0
        self.inv_k_sq[nonzero] = 1.0 / self.k_sq[nonzero]

        # --- 2/3 dealiasing mask (3D) ---
        kmax = N // 3
        mask_1d = np.abs(k) <= kmax
        self.dealias = mask_1d[:, None, None] & mask_1d[None, :, None] & mask_1d[None, None, :]

        # --- Nyquist mask: zero modes at k = ±N/2 ---
        # Nyquist modes have ambiguous phase for real signals and break the
        # divergence-free property after real-valued round-trips.
        nyquist_1d = np.abs(k) < (N // 2)
        self.no_nyquist = nyquist_1d[:, None, None] & nyquist_1d[None, :, None] & nyquist_1d[None, None, :]

        # --- Adaptive timestep safety cap (diffusive CFL for RK4) ---
        k_sq_max = 3 * (N // 2) ** 2  # worst case: corner wavenumber
        self.dt_max = 2.5 / (self.nu * k_sq_max + 1e-10)

    # ------------------------------------------------------------------
    # Initial conditions
    # ------------------------------------------------------------------

    def taylor_green_3d(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """3D Taylor-Green vortex initial condition.

        u =  sin(x)*cos(y)*cos(z)
        v = -cos(x)*sin(y)*cos(z)
        w = 0

        This is divergence-free by construction.

        Returns:
            (u, v, w): each (N, N, N) velocity component.
        """
        X, Y, Z = self.X, self.Y, self.Z
        u = np.sin(X) * np.cos(Y) * np.cos(Z)
        v = -np.cos(X) * np.sin(Y) * np.cos(Z)
        w = np.zeros_like(X)
        return u, v, w

    def multimode_3d(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Multi-mode 3D initial condition for non-trivial dynamics.

        Uses a superposition of modes to produce rich advection:
            u =  sin(x)*cos(y)*cos(z) + 0.5*cos(2x)*sin(y)*cos(z)
            v = -cos(x)*sin(y)*cos(z) - 0.25*sin(2x)*cos(y)*cos(z)
            w =  0.3*sin(x)*sin(y)*cos(2z)

        The result is projected onto the divergence-free subspace in
        Fourier space to ensure ∇·u = 0 exactly.

        Returns:
            (u, v, w): each (N, N, N) velocity component (divergence-free).
        """
        X, Y, Z = self.X, self.Y, self.Z
        u = np.sin(X) * np.cos(Y) * np.cos(Z) + 0.5 * np.cos(2 * X) * np.sin(Y) * np.cos(Z)
        v = -np.cos(X) * np.sin(Y) * np.cos(Z) - 0.25 * np.sin(2 * X) * np.cos(Y) * np.cos(Z)
        w = 0.3 * np.sin(X) * np.sin(Y) * np.cos(2 * Z)

        # Project onto divergence-free subspace
        u, v, w = self._leray_project_physical(u, v, w)
        return u, v, w

    # ------------------------------------------------------------------
    # Leray projection
    # ------------------------------------------------------------------

    def _leray_project(
        self,
        fx_hat: np.ndarray,
        fy_hat: np.ndarray,
        fz_hat: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Leray projection onto divergence-free subspace in Fourier space.

        P(F) = F - k * (k · F) / |k|²

        This removes the gradient (irrotational) component, leaving only
        the solenoidal (divergence-free) part. The k=0 mode is left unchanged
        (mean flow is preserved; its divergence is zero anyway).

        Args:
            fx_hat, fy_hat, fz_hat: Fourier-space vector field components.

        Returns:
            Projected (fx_hat, fy_hat, fz_hat).
        """
        # k · F
        kdotf = self.kx * fx_hat + self.ky * fy_hat + self.kz * fz_hat

        # k_i * (k · F) / |k|²
        proj = kdotf * self.inv_k_sq

        return (
            fx_hat - self.kx * proj,
            fy_hat - self.ky * proj,
            fz_hat - self.kz * proj,
        )

    def _leray_project_physical(
        self,
        u: np.ndarray,
        v: np.ndarray,
        w: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Leray-project a physical-space velocity field to be divergence-free.

        Also zeros Nyquist modes, which have ambiguous phase for real signals
        and would otherwise break the divergence-free property after the
        physical-space round-trip.
        """
        u_hat = np.fft.fftn(u) * self.no_nyquist
        v_hat = np.fft.fftn(v) * self.no_nyquist
        w_hat = np.fft.fftn(w) * self.no_nyquist
        u_hat, v_hat, w_hat = self._leray_project(u_hat, v_hat, w_hat)
        return (
            np.fft.ifftn(u_hat).real,
            np.fft.ifftn(v_hat).real,
            np.fft.ifftn(w_hat).real,
        )

    # ------------------------------------------------------------------
    # RHS computation
    # ------------------------------------------------------------------

    def _rhs(
        self,
        u_hat: np.ndarray,
        v_hat: np.ndarray,
        w_hat: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute projected RHS of the velocity equation in Fourier space.

        For each component i:
            N_i = -u_j * du_i/dx_j   (nonlinear advection, computed in physical space)
            V_i = -ν |k|² u_i_hat    (viscous term in Fourier space)
            F_i = FFT(N_i) + V_i
            F_proj = P(F)             (Leray projection)

        Args:
            u_hat, v_hat, w_hat: Velocity in Fourier space, each (N, N, N) complex.

        Returns:
            Projected RHS (du_hat/dt, dv_hat/dt, dw_hat/dt).
        """
        # --- Dealias velocity ---
        u_hat_d = u_hat * self.dealias
        v_hat_d = v_hat * self.dealias
        w_hat_d = w_hat * self.dealias

        # --- Recover physical-space velocity (dealiased) ---
        u = np.fft.ifftn(u_hat_d).real
        v = np.fft.ifftn(v_hat_d).real
        w = np.fft.ifftn(w_hat_d).real

        # --- Compute velocity gradients spectrally (dealiased) ---
        # du/dx, du/dy, du/dz
        dudx = np.fft.ifftn(1j * self.kx * u_hat_d).real
        dudy = np.fft.ifftn(1j * self.ky * u_hat_d).real
        dudz = np.fft.ifftn(1j * self.kz * u_hat_d).real

        dvdx = np.fft.ifftn(1j * self.kx * v_hat_d).real
        dvdy = np.fft.ifftn(1j * self.ky * v_hat_d).real
        dvdz = np.fft.ifftn(1j * self.kz * v_hat_d).real

        dwdx = np.fft.ifftn(1j * self.kx * w_hat_d).real
        dwdy = np.fft.ifftn(1j * self.ky * w_hat_d).real
        dwdz = np.fft.ifftn(1j * self.kz * w_hat_d).real

        # --- Nonlinear advection in physical space ---
        # N_i = -(u_j * du_i/dx_j)
        Nx = -(u * dudx + v * dudy + w * dudz)
        Ny = -(u * dvdx + v * dvdy + w * dvdz)
        Nz = -(u * dwdx + v * dwdy + w * dwdz)

        # --- Transform nonlinear terms to Fourier space ---
        Nx_hat = np.fft.fftn(Nx)
        Ny_hat = np.fft.fftn(Ny)
        Nz_hat = np.fft.fftn(Nz)

        # --- Viscous term (full spectrum, no dealiasing needed) ---
        visc_x = -self.nu * self.k_sq * u_hat
        visc_y = -self.nu * self.k_sq * v_hat
        visc_z = -self.nu * self.k_sq * w_hat

        # --- Combine ---
        fx_hat = Nx_hat + visc_x
        fy_hat = Ny_hat + visc_y
        fz_hat = Nz_hat + visc_z

        # --- Leray projection to remove pressure gradient ---
        return self._leray_project(fx_hat, fy_hat, fz_hat)

    # ------------------------------------------------------------------
    # Time integration
    # ------------------------------------------------------------------

    def _adaptive_dt(self, u: np.ndarray, v: np.ndarray, w: np.ndarray) -> float:
        """Compute adaptive timestep from CFL condition.

        dt = cfl_target * dx / max(|velocity|), capped by diffusive limit.
        """
        speed = np.sqrt(u**2 + v**2 + w**2)
        U_max = float(speed.max())
        if U_max < 1e-10:
            return self.dt_max
        dt = self.cfl_target * self.dx / U_max
        return min(dt, self.dt_max)

    def _rk4_step(
        self,
        u_hat: np.ndarray,
        v_hat: np.ndarray,
        w_hat: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Advance one RK4 step in Fourier space."""
        k1u, k1v, k1w = self._rhs(u_hat, v_hat, w_hat)

        k2u, k2v, k2w = self._rhs(
            u_hat + 0.5 * dt * k1u,
            v_hat + 0.5 * dt * k1v,
            w_hat + 0.5 * dt * k1w,
        )

        k3u, k3v, k3w = self._rhs(
            u_hat + 0.5 * dt * k2u,
            v_hat + 0.5 * dt * k2v,
            w_hat + 0.5 * dt * k2w,
        )

        k4u, k4v, k4w = self._rhs(
            u_hat + dt * k3u,
            v_hat + dt * k3v,
            w_hat + dt * k3w,
        )

        factor = dt / 6.0
        u_new = u_hat + factor * (k1u + 2 * k2u + 2 * k3u + k4u)
        v_new = v_hat + factor * (k1v + 2 * k2v + 2 * k3v + k4v)
        w_new = w_hat + factor * (k1w + 2 * k2w + 2 * k3w + k4w)

        # Re-project to prevent divergence drift from floating-point accumulation
        return self._leray_project(u_new, v_new, w_new)

    # ------------------------------------------------------------------
    # Main solver
    # ------------------------------------------------------------------

    def solve(
        self,
        T_final: float,
        N_snapshots: int,
        initial_condition: (
            tuple[np.ndarray, np.ndarray, np.ndarray]
            | Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]
            | None
        ) = None,
        verbose: bool = False,
    ) -> dict[str, np.ndarray]:
        """Run full 3D simulation with adaptive timestepping.

        Args:
            T_final: End time.
            N_snapshots: Number of evenly-spaced snapshots (including t=0).
            initial_condition: Tuple (u0, v0, w0) each (N, N, N), or a callable
                (X, Y, Z) -> (u, v, w), or None for Taylor-Green vortex.
            verbose: Print progress.

        Returns:
            Dict with standardized keys:
                'velocity_components': [u(N,N,N,T), v(N,N,N,T), w(N,N,N,T)]
                'coordinates':         [x(N,), y(N,), z(N,)]
                'time':                (N_snapshots,)
                'spatial_dim':         3
                'Re':                  Reynolds number
                'nu':                  kinematic viscosity
                'diagnostics':         dict with solver metadata
        """
        N = self.N

        # --- Initial condition ---
        if initial_condition is None:
            u0, v0, w0 = self.taylor_green_3d()
        elif callable(initial_condition):
            u0, v0, w0 = initial_condition(self.X, self.Y, self.Z)
        else:
            u0, v0, w0 = initial_condition
            u0 = np.asarray(u0, dtype=np.float64)
            v0 = np.asarray(v0, dtype=np.float64)
            w0 = np.asarray(w0, dtype=np.float64)

        u_hat = np.fft.fftn(u0)
        v_hat = np.fft.fftn(v0)
        w_hat = np.fft.fftn(w0)

        # --- Snapshot times ---
        t_save = np.linspace(0, T_final, N_snapshots)

        # --- Allocate output arrays ---
        u_save = np.empty((N, N, N, N_snapshots))
        v_save = np.empty((N, N, N, N_snapshots))
        w_save = np.empty((N, N, N, N_snapshots))

        # --- Save initial state ---
        u_save[:, :, :, 0] = u0
        v_save[:, :, :, 0] = v0
        w_save[:, :, :, 0] = w0

        # --- Diagnostics ---
        dt_history: list[float] = []
        cfl_history: list[float] = []
        energy: list[float] = [self.kinetic_energy(u0, v0, w0)]

        # --- Time-stepping loop ---
        t = 0.0
        save_idx = 1
        step_count = 0

        while save_idx < N_snapshots:
            # Velocity for CFL
            u = np.fft.ifftn(u_hat).real
            v = np.fft.ifftn(v_hat).real
            w = np.fft.ifftn(w_hat).real
            dt = self._adaptive_dt(u, v, w)

            # Don't overshoot the next save time
            t_next_save = t_save[save_idx]
            if t + dt >= t_next_save - 1e-14:
                dt = t_next_save - t

            # RK4 step
            u_hat, v_hat, w_hat = self._rk4_step(u_hat, v_hat, w_hat, dt)
            t += dt
            step_count += 1

            # Track diagnostics
            U_max = float(np.sqrt(u**2 + v**2 + w**2).max())
            dt_history.append(dt)
            cfl_history.append(U_max * dt / self.dx if self.dx > 0 else 0.0)

            # Save snapshot if we've reached the next save time
            if t >= t_next_save - 1e-14:
                # Round-trip through physical space and re-project to ensure
                # saved fields are both real-valued AND divergence-free.
                # (Complex arithmetic in RK4 breaks Hermitian symmetry slightly;
                # .real discards the asymmetry but also breaks k·u_hat=0.)
                u, v, w = self._leray_project_physical(
                    np.fft.ifftn(u_hat).real,
                    np.fft.ifftn(v_hat).real,
                    np.fft.ifftn(w_hat).real,
                )
                # Update internal state to match saved fields
                u_hat = np.fft.fftn(u)
                v_hat = np.fft.fftn(v)
                w_hat = np.fft.fftn(w)
                u_save[:, :, :, save_idx] = u
                v_save[:, :, :, save_idx] = v
                w_save[:, :, :, save_idx] = w
                energy.append(self.kinetic_energy(u, v, w))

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
            "velocity_components": [u_save, v_save, w_save],
            "coordinates": [self.x, self.y, self.z],
            "time": t_save,
            "spatial_dim": 3,
            "Re": self.Re,
            "nu": self.nu,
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

    def kinetic_energy(self, u: np.ndarray, v: np.ndarray, w: np.ndarray) -> float:
        """Total kinetic energy: E = 0.5 ∫∫∫ (u² + v² + w²) dx dy dz."""
        return 0.5 * float(np.sum(u**2 + v**2 + w**2)) * self.dx**3

    def max_divergence(self, u: np.ndarray, v: np.ndarray, w: np.ndarray | None = None) -> float:
        """Max pointwise divergence (should be ~machine eps after Leray projection).

        Args:
            u, v: Velocity fields (N, N, N).
            w: z-velocity (N, N, N). If None, computes 2D divergence.

        Returns:
            max|∂u/∂x + ∂v/∂y + ∂w/∂z| computed spectrally.
        """
        u_hat = np.fft.fftn(u)
        v_hat = np.fft.fftn(v)
        div_hat = 1j * self.kx * u_hat + 1j * self.ky * v_hat
        if w is not None:
            w_hat = np.fft.fftn(w)
            div_hat += 1j * self.kz * w_hat
        div = np.fft.ifftn(div_hat).real
        return float(np.abs(div).max())
