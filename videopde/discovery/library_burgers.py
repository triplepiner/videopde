"""Candidate library for 1D viscous Burgers equation discovery.

The 1D viscous Burgers equation is

    ∂u/∂t + u·∂u/∂x = ν·∂²u/∂x²

which in SINDy form has exactly two active terms:

    ∂u/∂t = (-1)·(u·∂u/∂x)  +  ν·(∂²u/∂x²)

The library here is intentionally minimal — 8 candidates — to match the
canonical "Burgers benchmark" used in the SINDy literature.

This file is fully standalone: it does not import or modify any existing
discovery code.  It exposes ``BurgersLibrary`` with a ``build`` method
that returns ``(theta, dudt, feature_names)`` in the same convention as
``CandidateLibrary`` in ``library.py``.

Spatial derivatives are computed with second-order central finite
differences and periodic boundary conditions (``np.roll``) by default,
but an alternative ``deriv_fn`` can be injected — used by the spectral
derivatives experiment.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


# Standardized feature names — used by SINDy and ground-truth comparators.
BURGERS_FEATURE_NAMES: list[str] = [
    "1",
    "u",
    "u^2",
    "u^3",
    "du/dx",
    "d2u/dx2",
    "u*du/dx",
    "u^2*du/dx",
]


def _central_first(field: np.ndarray, dx: float) -> np.ndarray:
    """1st-order spatial derivative along axis 0, periodic, 2nd-order accurate."""
    return (np.roll(field, -1, axis=0) - np.roll(field, 1, axis=0)) / (2.0 * dx)


def _central_second(field: np.ndarray, dx: float) -> np.ndarray:
    """2nd-order spatial derivative along axis 0, periodic, 2nd-order accurate."""
    return (
        np.roll(field, -1, axis=0) - 2.0 * field + np.roll(field, 1, axis=0)
    ) / (dx * dx)


class BurgersLibrary:
    """8-term candidate library for 1D viscous Burgers discovery.

    Args:
        deriv_fn: Optional callable (field, dx, order) -> derivative,
            for swapping in spectral derivatives instead of FD.
            ``order`` is 1 or 2.  If None, second-order central differences
            with periodic BCs are used.
    """

    feature_names: list[str] = BURGERS_FEATURE_NAMES

    def __init__(
        self,
        deriv_fn: Callable[[np.ndarray, float, int], np.ndarray] | None = None,
    ) -> None:
        self.deriv_fn = deriv_fn

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(
        self,
        velocity_dict: dict,
        grid_spacing: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Build the candidate library matrix and time-derivative target.

        Args:
            velocity_dict: Standardized solver output. Must contain
                'velocity' with shape (N, T, 1) or a key 'velocity_components'
                whose first entry is an (N, T) array, plus 'coordinates'
                (list of one 1D coordinate array) and 'time'.
            grid_spacing: Optional dx override. If None, inferred from
                ``velocity_dict['coordinates'][0]``.

        Returns:
            theta: (M, 8) library matrix.
            dudt:  (M,) time derivative target.
            feature_names: List of 8 candidate names (== ``feature_names``).
        """
        u = self._extract_u(velocity_dict)  # (N, T)
        x = velocity_dict["coordinates"][0]
        t = velocity_dict["time"]

        if grid_spacing is None:
            dx = float(x[1] - x[0])
        else:
            dx = float(grid_spacing)
        dt = float(t[1] - t[0])

        # --- Time derivative: central difference on the interior ---
        N, T = u.shape
        if T < 3:
            raise ValueError("Need at least 3 snapshots for time derivative.")
        u_t = (u[:, 2:] - u[:, :-2]) / (2.0 * dt)  # (N, T - 2)
        u_inner = u[:, 1:-1]  # (N, T - 2)

        # --- Spatial derivatives on the interior ---
        u_x = self._derivative(u_inner, dx, order=1)  # (N, T - 2)
        u_xx = self._derivative(u_inner, dx, order=2)  # (N, T - 2)

        # --- Flatten to M = N · (T - 2) samples ---
        M = N * (T - 2)
        u_flat = u_inner.reshape(M)
        ux_flat = u_x.reshape(M)
        uxx_flat = u_xx.reshape(M)
        dudt_flat = u_t.reshape(M)

        ones = np.ones(M)
        columns = [
            ones,
            u_flat,
            u_flat * u_flat,
            u_flat * u_flat * u_flat,
            ux_flat,
            uxx_flat,
            u_flat * ux_flat,
            u_flat * u_flat * ux_flat,
        ]

        theta = np.column_stack(columns)
        assert theta.shape == (M, len(self.feature_names))
        return theta, dudt_flat, list(self.feature_names)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _extract_u(self, vd: dict) -> np.ndarray:
        if "velocity" in vd and isinstance(vd["velocity"], np.ndarray):
            v = vd["velocity"]
            if v.ndim == 3:  # (N, T, 1)
                return v[..., 0]
            if v.ndim == 2:  # (N, T)
                return v
        if "velocity_components" in vd:
            comp = vd["velocity_components"][0]
            return np.asarray(comp)
        raise KeyError("Could not find 1D velocity field in velocity_dict.")

    def _derivative(self, field: np.ndarray, dx: float, order: int) -> np.ndarray:
        """Spatial derivative along axis 0 (the N axis).

        Uses ``self.deriv_fn`` when provided, else central FD.
        """
        if self.deriv_fn is not None:
            return self.deriv_fn(field, dx, order)
        if order == 1:
            return _central_first(field, dx)
        if order == 2:
            return _central_second(field, dx)
        raise ValueError(f"Order must be 1 or 2, got {order}.")


# ----------------------------------------------------------------------
# Ground truth for Burgers
# ----------------------------------------------------------------------


def get_burgers_ground_truth(nu: float) -> dict[str, float]:
    """Ground-truth term coefficients for 1D viscous Burgers.

    ∂u/∂t = -1·(u·∂u/∂x) + ν·(∂²u/∂x²)
    """
    return {
        "u*du/dx": -1.0,
        "d2u/dx2": float(nu),
    }
