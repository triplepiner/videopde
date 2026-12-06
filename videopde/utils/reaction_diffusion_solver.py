"""FitzHugh-Nagumo reaction-diffusion solver for synthetic data generation.

Solves the 2-component FitzHugh-Nagumo system on a periodic domain
``[0, 2π]²``:

    ∂u/∂t = D_u·∇²u + u - u³ - v
    ∂v/∂t = D_v·∇²v + ε·(u - γ·v)

with defaults ``D_u=1.0, D_v=0.05, ε=0.1, γ=0.5``.

Numerical method — Strang-split IMEX:
    1. diffuse each field by dt/2 via the exact Fourier integrating factor
       ``û ← exp(-D·|k|²·dt/2)·û``  (unconditionally stable, exact for the
       linear diffusion operator),
    2. advance the reaction terms by a full dt with explicit RK4 in physical
       space,
    3. diffuse each field by dt/2 again.

The split is 2nd-order accurate in time and, because the stiff diffusion
operator is integrated exactly, lets us take comfortably large steps with
no diffusive CFL blow-up.

The output dictionary uses the same standardized keys as the NS and
Burgers solvers so the discovery tooling consumes it without changes.

Standalone module — no existing VideoPDE file is imported or modified.
"""

from __future__ import annotations

import numpy as np


class ReactionDiffusionSolver:
    """FitzHugh-Nagumo reaction-diffusion solver (2D periodic, pseudospectral).

    Args:
        D_u: Diffusion coefficient of the activator ``u``.
        D_v: Diffusion coefficient of the inhibitor ``v``.
        eps: Time-scale separation ``ε`` in the inhibitor equation.
        gamma: Linear decay coefficient ``γ`` in the inhibitor equation.
        N: Grid resolution (N×N).
        domain_size: Physical side length (default 2π).
        dt: Fixed integration timestep.
        seed: RNG seed for the small noise in the initial condition.
    """

    def __init__(
        self,
        D_u: float = 1.0,
        D_v: float = 0.05,
        eps: float = 0.1,
        gamma: float = 0.5,
        N: int = 64,
        domain_size: float = 2 * np.pi,
        dt: float = 0.01,
        seed: int = 0,
    ) -> None:
        self.D_u = float(D_u)
        self.D_v = float(D_v)
        self.eps = float(eps)
        self.gamma = float(gamma)
        self.N = int(N)
        self.L = float(domain_size)
        self.dx = self.L / self.N
        self.dt = float(dt)
        self.seed = int(seed)

        # --- Physical grid (cell-centered, periodic) ---
        self.x = np.linspace(0.0, self.L, self.N, endpoint=False)
        self.y = np.linspace(0.0, self.L, self.N, endpoint=False)
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="ij")

        # --- Spectral wavenumbers (physical, for domain length L) ---
        k_int = np.fft.fftfreq(self.N, d=1.0 / self.N)
        k = 2.0 * np.pi * k_int / self.L
        self.kx, self.ky = np.meshgrid(k, k, indexing="ij")
        self.k_sq = self.kx**2 + self.ky**2

    # ------------------------------------------------------------------
    # Initial conditions
    # ------------------------------------------------------------------

    def default_ic(self) -> tuple[np.ndarray, np.ndarray]:
        """Multi-mode initial condition with a small random perturbation.

            u0 = 0.5 cos(x) sin(y) + 0.3 sin(2x) cos(y) + 0.01·randn
            v0 = 0.25 cos(x) sin(y)
        """
        rng = np.random.default_rng(self.seed)
        X, Y = self.X, self.Y
        u0 = (
            0.5 * np.cos(X) * np.sin(Y)
            + 0.3 * np.sin(2 * X) * np.cos(Y)
            + 0.01 * rng.standard_normal(X.shape)
        )
        v0 = 0.25 * np.cos(X) * np.sin(Y)
        return u0, v0

    # ------------------------------------------------------------------
    # Reaction terms (explicit, physical space)
    # ------------------------------------------------------------------

    def _reaction(
        self, u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """FitzHugh-Nagumo reaction (no diffusion)."""
        f_u = u - u**3 - v
        f_v = self.eps * (u - self.gamma * v)
        return f_u, f_v

    def _rk4_reaction(
        self, u: np.ndarray, v: np.ndarray, dt: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """One explicit RK4 step of the reaction ODE (diffusion frozen)."""
        k1u, k1v = self._reaction(u, v)
        k2u, k2v = self._reaction(u + 0.5 * dt * k1u, v + 0.5 * dt * k1v)
        k3u, k3v = self._reaction(u + 0.5 * dt * k2u, v + 0.5 * dt * k2v)
        k4u, k4v = self._reaction(u + dt * k3u, v + dt * k3v)
        u_new = u + (dt / 6.0) * (k1u + 2 * k2u + 2 * k3u + k4u)
        v_new = v + (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
        return u_new, v_new

    # ------------------------------------------------------------------
    # Diffusion (exact integrating factor in Fourier space)
    # ------------------------------------------------------------------

    def _diffuse(
        self, u: np.ndarray, v: np.ndarray, dt: float
    ) -> tuple[np.ndarray, np.ndarray]:
        Eu = np.exp(-self.D_u * self.k_sq * dt)
        Ev = np.exp(-self.D_v * self.k_sq * dt)
        u_new = np.fft.ifft2(Eu * np.fft.fft2(u)).real
        v_new = np.fft.ifft2(Ev * np.fft.fft2(v)).real
        return u_new, v_new

    def _strang_step(
        self, u: np.ndarray, v: np.ndarray, dt: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Strang-split step: diffuse dt/2 → react dt → diffuse dt/2."""
        u, v = self._diffuse(u, v, dt / 2.0)
        u, v = self._rk4_reaction(u, v, dt)
        u, v = self._diffuse(u, v, dt / 2.0)
        return u, v

    # ------------------------------------------------------------------
    # Main entry
    # ------------------------------------------------------------------

    def solve(
        self,
        T_final: float = 30.0,
        N_snapshots: int = 100,
        initial_condition: tuple[np.ndarray, np.ndarray] | None = None,
        verbose: bool = False,
    ) -> dict:
        """Run the simulation.

        Args:
            T_final: End time (dynamics need 20-30 to develop).
            N_snapshots: Number of evenly-spaced snapshots, including t=0.
            initial_condition: Optional ``(u0, v0)`` tuple; defaults to
                ``default_ic``.
            verbose: Print progress.

        Returns:
            Standardized dict:
                'velocity_components': [u(N,N,T), v(N,N,T)]
                'velocity':            (N, N, T, 2)
                'coordinates':         [x, y]
                'time':                (N_snapshots,)
                'spatial_dim':         2
                'equation_type':       'reaction_diffusion'
                'params':              {D_u, D_v, eps, gamma}
                'diagnostics':         {total_steps, dt}
        """
        N = self.N
        dt = self.dt

        if initial_condition is None:
            u, v = self.default_ic()
        else:
            u0, v0 = initial_condition
            u = np.asarray(u0, dtype=np.float64).copy()
            v = np.asarray(v0, dtype=np.float64).copy()

        # Build the integer step plan so snapshots land on exact step counts.
        total_steps = int(round(T_final / dt))
        t_save = np.linspace(0.0, T_final, N_snapshots)
        # Snapshot step indices (rounded onto the integer step grid).
        save_steps = np.unique(
            np.clip(np.round(t_save / dt).astype(int), 0, total_steps)
        )
        # Guard: if rounding collapsed snapshots, fall back to a linspace of indices.
        if save_steps.size < N_snapshots:
            save_steps = np.unique(
                np.linspace(0, total_steps, N_snapshots).astype(int)
            )

        u_save = np.empty((N, N, save_steps.size))
        v_save = np.empty((N, N, save_steps.size))
        actual_times = save_steps * dt

        save_set = set(int(s) for s in save_steps)
        save_idx = 0
        if 0 in save_set:
            u_save[:, :, save_idx] = u
            v_save[:, :, save_idx] = v
            save_idx += 1

        for step in range(1, total_steps + 1):
            u, v = self._strang_step(u, v, dt)
            if step in save_set:
                u_save[:, :, save_idx] = u
                v_save[:, :, save_idx] = v
                if verbose:
                    print(
                        f"  snapshot {save_idx}/{save_steps.size - 1}"
                        f"  t={step * dt:.3f}/{T_final:.1f}"
                        f"  u∈[{u.min():.3f},{u.max():.3f}]"
                        f"  v∈[{v.min():.3f},{v.max():.3f}]"
                    )
                save_idx += 1

        velocity = np.stack([u_save, v_save], axis=-1)  # (N, N, T, 2)
        return {
            "velocity_components": [u_save, v_save],
            "velocity": velocity,
            "coordinates": [self.x, self.y],
            "time": actual_times,
            "spatial_dim": 2,
            "equation_type": "reaction_diffusion",
            "params": {
                "D_u": self.D_u,
                "D_v": self.D_v,
                "eps": self.eps,
                "gamma": self.gamma,
            },
            "diagnostics": {
                "total_steps": total_steps,
                "dt": dt,
                "save_steps": save_steps,
            },
        }
