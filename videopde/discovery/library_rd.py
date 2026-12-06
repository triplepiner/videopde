"""Candidate library for FitzHugh-Nagumo reaction-diffusion discovery.

The 2-component FitzHugh-Nagumo system is

    ∂u/∂t = D_u·∇²u + u - u³ - v
    ∂v/∂t = D_v·∇²v + ε·u - ε·γ·v

Both equations are discovered from the SAME 14-term shared candidate
library — the algorithm must select different active terms for ``u`` and
``v`` from identical features, which is exactly the "not hardcoded for a
specific PDE" property we want to demonstrate.

Shared library (14 terms):
    polynomial:  [1, u, v, u², uv, v², u³, u²v, uv², v³]
    diffusion:   [d2u/dx2, d2u/dy2, d2v/dx2, d2v/dy2]

Ground truth:
    u-eq:  d2u/dx2 (D_u), d2u/dy2 (D_u), u (+1), u³ (-1), v (-1)
    v-eq:  d2v/dx2 (D_v), d2v/dy2 (D_v), u (+ε), v (-ε·γ)

This module imports ``FiniteDifferenceOperators`` from the existing
``derivatives`` module but does not modify it.  No other existing file is
touched.
"""

from __future__ import annotations

import numpy as np

from videopde.utils.derivatives import FiniteDifferenceOperators


RD_FEATURE_NAMES: list[str] = [
    "1",
    "u",
    "v",
    "u^2",
    "u*v",
    "v^2",
    "u^3",
    "u^2*v",
    "u*v^2",
    "v^3",
    "d2u/dx2",
    "d2u/dy2",
    "d2v/dx2",
    "d2v/dy2",
]


class ReactionDiffusionLibrary:
    """14-term shared candidate library for FitzHugh-Nagumo discovery.

    Args:
        deriv_operators: Optional pre-built derivative operator with the
            ``FiniteDifferenceOperators`` interface (``partial``).  If
            None, FD operators are built from the grid spacings at build
            time.  Allows swapping in ``SpectralDerivatives``.
    """

    feature_names: list[str] = RD_FEATURE_NAMES

    def __init__(self, deriv_operators=None) -> None:
        self.deriv_operators = deriv_operators

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(
        self,
        velocity_dict: dict,
        grid_spacings: tuple[float, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Build the candidate library and per-field time-derivative targets.

        Args:
            velocity_dict: Standardized solver output.  Must contain
                'velocity_components' = [u(Nx,Ny,T), v(Nx,Ny,T)],
                'coordinates' = [x, y], and 'time'.
            grid_spacings: Optional ``(dx, dy)`` override.

        Returns:
            theta: (M, 14) candidate-library matrix.
            dudt:  (M, 2) time-derivative targets — column 0 = ∂u/∂t,
                   column 1 = ∂v/∂t.
            feature_names: the 14 term names.
        """
        u_full = np.asarray(velocity_dict["velocity_components"][0])  # (Nx,Ny,T)
        v_full = np.asarray(velocity_dict["velocity_components"][1])
        x = velocity_dict["coordinates"][0]
        y = velocity_dict["coordinates"][1]
        t = velocity_dict["time"]

        if grid_spacings is None:
            dx = float(x[1] - x[0])
            dy = float(y[1] - y[0])
        else:
            dx, dy = grid_spacings

        ops = self.deriv_operators
        if ops is None:
            ops = FiniteDifferenceOperators(dx, dy)

        Nx, Ny, T = u_full.shape
        if T < 3:
            raise ValueError("Need at least 3 snapshots for time derivative.")

        # Non-uniform dt safe central difference: assume uniform; use dt mean.
        dt = float(np.mean(np.diff(t)))

        # --- Time derivatives (central diff on interior snapshots) ---
        u_t = (u_full[:, :, 2:] - u_full[:, :, :-2]) / (2.0 * dt)  # (Nx,Ny,T-2)
        v_t = (v_full[:, :, 2:] - v_full[:, :, :-2]) / (2.0 * dt)
        u_in = u_full[:, :, 1:-1]  # (Nx,Ny,T-2)
        v_in = v_full[:, :, 1:-1]

        # --- Spatial second derivatives on the interior time slices ---
        # FD operators act on leading spatial axes (0, 1); trailing = time.
        d2u_dx2 = ops.partial(u_in, axis=0, order=2)
        d2u_dy2 = ops.partial(u_in, axis=1, order=2)
        d2v_dx2 = ops.partial(v_in, axis=0, order=2)
        d2v_dy2 = ops.partial(v_in, axis=1, order=2)

        # --- Flatten to M = Nx·Ny·(T-2) samples ---
        M = Nx * Ny * (T - 2)
        u = u_in.reshape(M)
        v = v_in.reshape(M)
        uxx = d2u_dx2.reshape(M)
        uyy = d2u_dy2.reshape(M)
        vxx = d2v_dx2.reshape(M)
        vyy = d2v_dy2.reshape(M)
        ones = np.ones(M)

        columns = [
            ones,            # 1
            u,               # u
            v,               # v
            u * u,           # u^2
            u * v,           # u*v
            v * v,           # v^2
            u * u * u,       # u^3
            u * u * v,       # u^2*v
            u * v * v,       # u*v^2
            v * v * v,       # v^3
            uxx,             # d2u/dx2
            uyy,             # d2u/dy2
            vxx,             # d2v/dx2
            vyy,             # d2v/dy2
        ]
        theta = np.column_stack(columns)  # (M, 14)
        dudt = np.column_stack([u_t.reshape(M), v_t.reshape(M)])  # (M, 2)

        assert theta.shape == (M, len(self.feature_names))
        return theta, dudt, list(self.feature_names)


# ----------------------------------------------------------------------
# Ground truth
# ----------------------------------------------------------------------


def get_fitzhugh_nagumo_ground_truth(
    D_u: float = 1.0,
    D_v: float = 0.05,
    eps: float = 0.1,
    gamma: float = 0.5,
) -> dict[str, dict[str, float]]:
    """Ground-truth term coefficients for FitzHugh-Nagumo.

    Returns:
        {'u': {term: coeff}, 'v': {term: coeff}}.
    """
    u_eq = {
        "d2u/dx2": float(D_u),
        "d2u/dy2": float(D_u),
        "u": 1.0,
        "u^3": -1.0,
        "v": -1.0,
    }
    v_eq = {
        "d2v/dx2": float(D_v),
        "d2v/dy2": float(D_v),
        "u": float(eps),
        "v": float(-eps * gamma),
    }
    return {"u": u_eq, "v": v_eq}
