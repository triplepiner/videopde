"""Candidate function library builder for SINDy regression.

Constructs the library matrix Θ(u*) where each column is a candidate
PDE term evaluated on the spatiotemporal grid. The library is fully
dimension-agnostic: spatial_dim is auto-detected from the data shape.

Two modes:
    build()           — velocity form: targets ∂u_i/∂t. The full NS
                        momentum equation includes -∇p which is NOT in
                        the library, so velocity-form SINDy cannot
                        recover clean NS from velocity data alone.

    build_vorticity() — vorticity form: targets ∂ω/∂t.  The 2D NS
                        vorticity equation ∂ω/∂t = -(u·∇)ω + ν∇²ω
                        has no pressure term, making it the standard
                        choice for SINDy-based NS discovery.

For velocity form (2D, poly_degree=2, deriv_order=2, advection=True):
    18 terms: 1 + [u,v] + [u²,uv,v²] + 4 first derivs + 4 second
    derivs + 2 mixed derivs + 2 advection.

For vorticity form (2D, poly_degree=2, deriv_order=2, advection=True):
    10 terms: 1 + [ω] + [ω²] + [∂ω/∂x, ∂ω/∂y] + [∂²ω/∂x², ∂²ω/∂y²]
    + [∂²ω/∂x∂y] + [u·∂ω/∂x, v·∂ω/∂y] + [(u·∇)ω]

The theta matrix is (M, K) where M = prod(spatial) * T_inner and
K = number of library terms.
"""

from __future__ import annotations

from itertools import combinations_with_replacement
from typing import Sequence

import numpy as np

from videopde.utils.derivatives import FiniteDifferenceOperators

# Axis name labels for readable feature names
_AXIS_NAMES = ["x", "y", "z"]
_COMP_NAMES = ["u", "v", "w"]


class CandidateLibrary:
    """Builds the SINDy candidate function library Θ(u*).

    Args:
        poly_degree: Maximum polynomial degree for velocity terms.
        deriv_order: Maximum spatial derivative order.
        include_advection: Include advection terms (u·∇)u_i.
        spatial_dim: Spatial dimensionality. If None, auto-detected
            from velocity data shape at build time.
    """

    def __init__(
        self,
        poly_degree: int = 2,
        deriv_order: int = 2,
        include_advection: bool = True,
        spatial_dim: int | None = None,
    ) -> None:
        self.poly_degree = poly_degree
        self.deriv_order = deriv_order
        self.include_advection = include_advection
        self._spatial_dim = spatial_dim

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(
        self,
        velocity_dict: dict[str, np.ndarray],
        grid_spacings: Sequence[float],
        fd_operators: FiniteDifferenceOperators | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Build the full candidate library from velocity data.

        Args:
            velocity_dict: Must contain 'velocity' with shape
                (*spatial_dims, T, D).
            grid_spacings: Grid spacing per spatial dimension, e.g.
                (dx, dy) for 2D.
            fd_operators: Pre-built FD operators. Created from
                grid_spacings if None.

        Returns:
            theta: (M, K) library matrix.
            dudt:  (M, D) time derivative targets.
            feature_names: List of K human-readable term names.
        """
        velocity = velocity_dict["velocity"]  # (*spatial, T, D)
        D = velocity.shape[-1]
        spatial_dim = len(grid_spacings)
        self._spatial_dim = spatial_dim
        spatial_shape = velocity.shape[:spatial_dim]
        T = velocity.shape[spatial_dim]  # time axis

        if fd_operators is None:
            fd_operators = FiniteDifferenceOperators(*grid_spacings)

        dt = velocity_dict.get("dt", 1.0)

        # ----------------------------------------------------------
        # 1. Compute ∂u/∂t via central differences (T shrinks by 2)
        # ----------------------------------------------------------
        # velocity shape: (*spatial, T, D)
        time_axis = spatial_dim  # axis index of T
        dudt_full = (
            np.take(velocity, range(2, T), axis=time_axis)
            - np.take(velocity, range(0, T - 2), axis=time_axis)
        ) / (2.0 * dt)
        # dudt_full: (*spatial, T-2, D)
        T_inner = T - 2

        # Interior velocity (matching the T-2 interior time points)
        vel_inner = np.take(velocity, range(1, T - 1), axis=time_axis)
        # vel_inner: (*spatial, T_inner, D)

        # ----------------------------------------------------------
        # 2. Extract per-component fields: (*spatial, T_inner) each
        # ----------------------------------------------------------
        comp_fields: list[np.ndarray] = []
        for d in range(D):
            comp_fields.append(vel_inner[..., d])  # (*spatial, T_inner)

        # ----------------------------------------------------------
        # 3. Compute spatial derivatives on interior time points
        #    FD operators act on leading spatial axes (0..spatial_dim-1).
        #    Fields are (*spatial, T_inner) — spatial dims first, good.
        # ----------------------------------------------------------
        derivs = self._compute_derivatives(comp_fields, fd_operators)

        # ----------------------------------------------------------
        # 4. Flatten spatial + time → M samples
        # ----------------------------------------------------------
        M = int(np.prod(spatial_shape)) * T_inner

        # Flat velocity components: (M,) each
        flat_comps = [c.reshape(M) for c in comp_fields]

        # Flat derivatives: same keys, (M,) values
        flat_derivs: dict[str, np.ndarray] = {
            k: v.reshape(M) for k, v in derivs.items()
        }

        # Flat dudt: (M, D)
        dudt = dudt_full.reshape(M, D)

        # ----------------------------------------------------------
        # 5. Build library columns
        # ----------------------------------------------------------
        columns: list[tuple[str, np.ndarray]] = []

        # (a) Polynomial terms
        columns.extend(self._polynomial_terms(flat_comps, D))

        # (b) Pure derivative terms
        columns.extend(self._derivative_terms(flat_derivs))

        # (c) Advection terms (u·∇)u_i
        if self.include_advection:
            columns.extend(
                self._advection_terms(flat_comps, flat_derivs, D)
            )

        feature_names = [name for name, _ in columns]
        theta = np.column_stack([col for _, col in columns])  # (M, K)

        return theta, dudt, feature_names

    # ------------------------------------------------------------------
    # Term builders
    # ------------------------------------------------------------------

    def _polynomial_terms(
        self, flat_comps: list[np.ndarray], D: int
    ) -> list[tuple[str, np.ndarray]]:
        """Polynomial terms up to poly_degree in velocity components.

        Degree 0: [1]
        Degree 1: [u, v, ...]
        Degree 2: [u², uv, v², ...]
        """
        M = flat_comps[0].shape[0]
        terms: list[tuple[str, np.ndarray]] = []

        names = _COMP_NAMES[:D]

        for degree in range(0, self.poly_degree + 1):
            if degree == 0:
                terms.append(("1", np.ones(M)))
                continue
            # All monomials of exactly this degree in D variables
            for combo in combinations_with_replacement(range(D), degree):
                col = np.ones(M)
                name_parts: list[str] = []
                for idx in combo:
                    col = col * flat_comps[idx]
                    name_parts.append(names[idx])
                # Format: u^2, u*v, etc.
                name = _format_monomial(name_parts)
                terms.append((name, col))

        return terms

    def _compute_derivatives(
        self,
        comp_fields: list[np.ndarray],
        fd_ops: FiniteDifferenceOperators,
    ) -> dict[str, np.ndarray]:
        """Compute all spatial derivatives up to deriv_order.

        Returns dict mapping e.g. 'du/dx', 'd2u/dx2', 'd2u/dxdy'
        to (*spatial, T_inner) arrays.
        """
        D = len(comp_fields)
        sd = fd_ops.ndim
        derivs: dict[str, np.ndarray] = {}

        comp_names = _COMP_NAMES[:D]
        axis_names = _AXIS_NAMES[:sd]

        # First-order derivatives
        if self.deriv_order >= 1:
            for d_idx, cname in enumerate(comp_names):
                for ax, aname in enumerate(axis_names):
                    key = f"d{cname}/d{aname}"
                    derivs[key] = fd_ops.partial(comp_fields[d_idx], ax, order=1)

        # Second-order pure derivatives
        if self.deriv_order >= 2:
            for d_idx, cname in enumerate(comp_names):
                for ax, aname in enumerate(axis_names):
                    key = f"d2{cname}/d{aname}2"
                    derivs[key] = fd_ops.partial(comp_fields[d_idx], ax, order=2)

            # Mixed second derivatives: d²f/dx_i dx_j for i < j
            for d_idx, cname in enumerate(comp_names):
                for i in range(sd):
                    for j in range(i + 1, sd):
                        aname_i = axis_names[i]
                        aname_j = axis_names[j]
                        key = f"d2{cname}/d{aname_i}d{aname_j}"
                        # Apply ∂/∂x_j to ∂f/∂x_i
                        first = fd_ops.partial(comp_fields[d_idx], i, order=1)
                        derivs[key] = fd_ops.partial(first, j, order=1)

        return derivs

    def _derivative_terms(
        self, flat_derivs: dict[str, np.ndarray]
    ) -> list[tuple[str, np.ndarray]]:
        """Collect derivative columns in a consistent order."""
        terms: list[tuple[str, np.ndarray]] = []
        for key in sorted(flat_derivs.keys(), key=_deriv_sort_key):
            terms.append((key, flat_derivs[key]))
        return terms

    def _advection_terms(
        self,
        flat_comps: list[np.ndarray],
        flat_derivs: dict[str, np.ndarray],
        D: int,
    ) -> list[tuple[str, np.ndarray]]:
        """Advection terms (u·∇)u_i for each velocity component.

        For 2D: (u·∇)u = u·∂u/∂x + v·∂u/∂y
                (u·∇)v = u·∂v/∂x + v·∂v/∂y
        """
        sd = self._spatial_dim
        comp_names = _COMP_NAMES[:D]
        axis_names = _AXIS_NAMES[:sd]
        terms: list[tuple[str, np.ndarray]] = []

        for target_idx, target_name in enumerate(comp_names):
            # Sum over j: u_j * d(target)/d(x_j)
            advection = np.zeros_like(flat_comps[0])
            name_parts = []
            for j in range(sd):
                deriv_key = f"d{target_name}/d{axis_names[j]}"
                if deriv_key in flat_derivs:
                    advection = advection + flat_comps[j] * flat_derivs[deriv_key]
                    name_parts.append(
                        f"{comp_names[j]}*d{target_name}/d{axis_names[j]}"
                    )
            name = "(u.grad)" + target_name
            terms.append((name, advection))

        return terms

    # ------------------------------------------------------------------
    # Vorticity-form library (pressure-free)
    # ------------------------------------------------------------------

    def build_vorticity(
        self,
        velocity_dict: dict[str, np.ndarray],
        grid_spacings: Sequence[float],
        fd_operators: FiniteDifferenceOperators | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Build candidate library for the vorticity equation.

        2D: scalar ω, targets ∂ω/∂t.  Library includes advection and
            diffusion terms.  Returns (M, K), (M, 1), feature_names.

        3D: vector ω = (ω_x, ω_y, ω_z), targets ∂ω_i/∂t for each
            component.  Library includes advection, vortex stretching
            (ω·∇)u_i, and diffusion.  Returns (M, K), (M, 3),
            feature_names.  The same shared library is used for all
            three equations; STLSQ discovers the active terms per component.

        Requires velocity_dict to contain:
            'velocity': (*spatial, T, D) — velocity field
        Optionally:
            'omega': (*spatial, T)      — vorticity (2D only; computed
                                           from velocity via curl if absent)
            'dt': float                 — time step

        Args:
            velocity_dict: Data dict (see above).
            grid_spacings: Grid spacing per spatial dim, e.g. (dx, dy)
                for 2D or (dx, dy, dz) for 3D.
            fd_operators: Pre-built FD ops (created if None).

        Returns:
            theta:   (M, K) library matrix.
            domegadt: (M, 1) for 2D or (M, 3) for 3D — time derivative targets.
            feature_names: K term names.
        """
        spatial_dim = len(grid_spacings)
        self._spatial_dim = spatial_dim

        if spatial_dim == 3:
            return self._build_vorticity_3d(
                velocity_dict, grid_spacings, fd_operators
            )

        # ==============================================================
        # 2D path — unchanged
        # ==============================================================
        velocity = velocity_dict["velocity"]  # (*spatial, T, D)
        spatial_shape = velocity.shape[:spatial_dim]
        T = velocity.shape[spatial_dim]
        D = velocity.shape[-1]

        if fd_operators is None:
            fd_operators = FiniteDifferenceOperators(*grid_spacings)

        dt = velocity_dict.get("dt", 1.0)

        # --- Vorticity: compute from velocity if not provided ---
        if "omega" in velocity_dict:
            omega_full = velocity_dict["omega"]  # (*spatial, T)
        else:
            # ω = ∂v/∂x - ∂u/∂y  (2D)
            # For each time step, compute curl
            omega_full = np.zeros((*spatial_shape, T))
            for t_idx in range(T):
                u_t = velocity[..., t_idx, 0]  # (*spatial)
                v_t = velocity[..., t_idx, 1]  # (*spatial)
                omega_full[..., t_idx] = (
                    fd_operators.partial(v_t, 0, order=1)
                    - fd_operators.partial(u_t, 1, order=1)
                )

        # --- Time derivative via central differences ---
        time_axis = spatial_dim
        domegadt_full = (
            np.take(omega_full, range(2, T), axis=time_axis)
            - np.take(omega_full, range(0, T - 2), axis=time_axis)
        ) / (2.0 * dt)
        T_inner = T - 2

        # Interior fields at matching time points
        omega_inner = np.take(omega_full, range(1, T - 1), axis=time_axis)
        vel_inner = np.take(velocity, range(1, T - 1), axis=time_axis)

        # Velocity components: (*spatial, T_inner) each
        comp_fields = [vel_inner[..., d] for d in range(D)]

        # --- Spatial derivatives of omega ---
        axis_names = _AXIS_NAMES[:spatial_dim]
        comp_names = _COMP_NAMES[:D]
        omega_derivs: dict[str, np.ndarray] = {}

        if self.deriv_order >= 1:
            for ax, aname in enumerate(axis_names):
                omega_derivs[f"domega/d{aname}"] = fd_operators.partial(
                    omega_inner, ax, order=1
                )

        if self.deriv_order >= 2:
            for ax, aname in enumerate(axis_names):
                omega_derivs[f"d2omega/d{aname}2"] = fd_operators.partial(
                    omega_inner, ax, order=2
                )
            # Mixed
            for i in range(spatial_dim):
                for j in range(i + 1, spatial_dim):
                    key = f"d2omega/d{axis_names[i]}d{axis_names[j]}"
                    first = fd_operators.partial(omega_inner, i, order=1)
                    omega_derivs[key] = fd_operators.partial(first, j, order=1)

        # --- Flatten to (M,) ---
        M = int(np.prod(spatial_shape)) * T_inner
        flat_omega = omega_inner.reshape(M)
        flat_comps = [c.reshape(M) for c in comp_fields]
        flat_omega_derivs = {k: v.reshape(M) for k, v in omega_derivs.items()}
        domegadt = domegadt_full.reshape(M, 1)

        # --- Build columns ---
        columns: list[tuple[str, np.ndarray]] = []

        # Constant
        columns.append(("1", np.ones(M)))

        # Polynomial in omega
        if self.poly_degree >= 1:
            columns.append(("omega", flat_omega))
        if self.poly_degree >= 2:
            columns.append(("omega^2", flat_omega**2))

        # Derivatives of omega
        for key in sorted(flat_omega_derivs.keys(), key=_deriv_sort_key_omega):
            columns.append((key, flat_omega_derivs[key]))

        # Advection-related terms.
        # Include EITHER individual cross terms OR the combined advection
        # to avoid exact collinearity ((u·∇)ω ≡ u·∂ω/∂x + v·∂ω/∂y).
        if self.include_advection:
            # Individual velocity × ω-gradient terms: u_j * ∂ω/∂x_j
            for j in range(spatial_dim):
                dkey = f"domega/d{axis_names[j]}"
                if dkey in flat_omega_derivs:
                    name = f"{comp_names[j]}*domega/d{axis_names[j]}"
                    columns.append(
                        (name, flat_comps[j] * flat_omega_derivs[dkey])
                    )

        feature_names = [name for name, _ in columns]
        theta = np.column_stack([col for _, col in columns])

        return theta, domegadt, feature_names

    # ------------------------------------------------------------------
    # 3D vorticity library (with vortex stretching)
    # ------------------------------------------------------------------

    def _build_vorticity_3d(
        self,
        velocity_dict: dict[str, np.ndarray],
        grid_spacings: Sequence[float],
        fd_operators: FiniteDifferenceOperators | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Build 3D vorticity library with vortex stretching.

        The 3D vorticity equation is:
            ∂ω_i/∂t = -(u·∇)ω_i + (ω·∇)u_i + ν∇²ω_i

        The (ω·∇)u term is vortex stretching — unique to 3D and
        responsible for the turbulent energy cascade.

        A shared library is built for all three vorticity components.
        Each equation's STLSQ regression discovers its active terms.
        """
        velocity = velocity_dict["velocity"]  # (Nx, Ny, Nz, T, 3)
        spatial_shape = velocity.shape[:3]
        T = velocity.shape[3]

        if fd_operators is None:
            fd_operators = FiniteDifferenceOperators(*grid_spacings)

        dt = velocity_dict.get("dt", 1.0)
        axis_names = _AXIS_NAMES[:3]
        comp_names = _COMP_NAMES[:3]
        omega_names = ["omega_x", "omega_y", "omega_z"]

        # --- Compute 3D vorticity via curl ---
        omega_full: list[np.ndarray] = [
            np.zeros((*spatial_shape, T)) for _ in range(3)
        ]
        for t_idx in range(T):
            u_t = velocity[..., t_idx, 0]
            v_t = velocity[..., t_idx, 1]
            w_t = velocity[..., t_idx, 2]
            ox, oy, oz = fd_operators.curl(u_t, v_t, w_t)
            omega_full[0][..., t_idx] = ox
            omega_full[1][..., t_idx] = oy
            omega_full[2][..., t_idx] = oz

        # --- Time derivatives (central differences) ---
        time_axis = 3
        T_inner = T - 2
        domegadt_comps: list[np.ndarray] = []
        for omega_i in omega_full:
            domegadt_i = (
                np.take(omega_i, range(2, T), axis=time_axis)
                - np.take(omega_i, range(0, T - 2), axis=time_axis)
            ) / (2.0 * dt)
            domegadt_comps.append(domegadt_i)

        # --- Interior fields ---
        omega_inner = [
            np.take(o, range(1, T - 1), axis=time_axis) for o in omega_full
        ]
        vel_inner = np.take(velocity, range(1, T - 1), axis=time_axis)
        comp_fields = [vel_inner[..., d] for d in range(3)]

        # --- Flatten ---
        M = int(np.prod(spatial_shape)) * T_inner
        flat_omega = [o.reshape(M) for o in omega_inner]
        flat_comps = [c.reshape(M) for c in comp_fields]
        domegadt = np.column_stack([d.reshape(M) for d in domegadt_comps])

        # --- Spatial derivatives of ALL omega components ---
        flat_omega_derivs: dict[str, np.ndarray] = {}
        for i, oname in enumerate(omega_names):
            if self.deriv_order >= 1:
                for ax, aname in enumerate(axis_names):
                    key = f"d{oname}/d{aname}"
                    flat_omega_derivs[key] = fd_operators.partial(
                        omega_inner[i], ax, order=1
                    ).reshape(M)

            if self.deriv_order >= 2:
                for ax, aname in enumerate(axis_names):
                    key = f"d2{oname}/d{aname}2"
                    flat_omega_derivs[key] = fd_operators.partial(
                        omega_inner[i], ax, order=2
                    ).reshape(M)
                for j in range(3):
                    for k in range(j + 1, 3):
                        key = f"d2{oname}/d{axis_names[j]}d{axis_names[k]}"
                        first = fd_operators.partial(omega_inner[i], j, order=1)
                        flat_omega_derivs[key] = fd_operators.partial(
                            first, k, order=1
                        ).reshape(M)

        # --- Spatial derivatives of velocity (for stretching) ---
        flat_vel_derivs: dict[str, np.ndarray] = {}
        for i, cname in enumerate(comp_names):
            for ax, aname in enumerate(axis_names):
                key = f"d{cname}/d{aname}"
                flat_vel_derivs[key] = fd_operators.partial(
                    comp_fields[i], ax, order=1
                ).reshape(M)

        # --- Build columns ---
        columns: list[tuple[str, np.ndarray]] = []

        # Constant
        columns.append(("1", np.ones(M)))

        # Polynomial in omega components
        if self.poly_degree >= 1:
            for i, oname in enumerate(omega_names):
                columns.append((oname, flat_omega[i]))
        if self.poly_degree >= 2:
            for combo in combinations_with_replacement(range(3), 2):
                name_parts = [omega_names[c] for c in combo]
                col = np.ones(M)
                for c in combo:
                    col = col * flat_omega[c]
                columns.append((_format_monomial(name_parts), col))

        # Derivatives of omega components
        for key in sorted(flat_omega_derivs.keys(), key=_deriv_sort_key_omega):
            columns.append((key, flat_omega_derivs[key]))

        # Advection: u_j * ∂ω_i/∂x_j for each vorticity component
        if self.include_advection:
            for i, oname in enumerate(omega_names):
                for j in range(3):
                    dkey = f"d{oname}/d{axis_names[j]}"
                    if dkey in flat_omega_derivs:
                        name = f"{comp_names[j]}*d{oname}/d{axis_names[j]}"
                        columns.append(
                            (name, flat_comps[j] * flat_omega_derivs[dkey])
                        )

            # Vortex stretching: ω_j * ∂u_i/∂x_j for each velocity component
            for i, cname in enumerate(comp_names):
                for j in range(3):
                    dkey = f"d{cname}/d{axis_names[j]}"
                    if dkey in flat_vel_derivs:
                        name = f"{omega_names[j]}*d{cname}/d{axis_names[j]}"
                        columns.append(
                            (name, flat_omega[j] * flat_vel_derivs[dkey])
                        )

        feature_names = [name for name, _ in columns]
        theta = np.column_stack([col for _, col in columns])

        return theta, domegadt, feature_names

    # ------------------------------------------------------------------
    # Library introspection
    # ------------------------------------------------------------------

    def describe(self, feature_names: list[str]) -> str:
        """Return a human-readable summary of library contents."""
        lines = [f"Candidate library ({len(feature_names)} terms):"]
        for i, name in enumerate(feature_names):
            lines.append(f"  [{i:2d}] {name}")
        return "\n".join(lines)


# ======================================================================
# Ground-truth helper
# ======================================================================


def get_navier_stokes_ground_truth(
    spatial_dim: int,
    Re: float,
    feature_names: list[str],
) -> tuple[dict[str, float], np.ndarray]:
    """Return ground-truth active terms and coefficients for incompressible NS.

    For 2D NS:
        ∂u/∂t = -(u·∇)u + ν∇²u
        ∂v/∂t = -(u·∇)v + ν∇²v

    Active terms per component:
        advection: coefficient -1
        Laplacian (∂²/∂x² + ∂²/∂y²): coefficient ν = 1/Re each

    Args:
        spatial_dim: 2 or 3.
        Re: Reynolds number.
        feature_names: Library feature names from CandidateLibrary.build().

    Returns:
        gt_terms: Dict mapping equation label to dict of
            {feature_name: coefficient}. Keys are 'du/dt', 'dv/dt'
            (and 'dw/dt' for 3D).
        gt_coefficients: (D, K) array of ground-truth coefficients
            aligned with feature_names.
    """
    nu = 1.0 / Re
    D = spatial_dim
    K = len(feature_names)
    comp_names = _COMP_NAMES[:D]
    axis_names = _AXIS_NAMES[:D]

    gt_terms: dict[str, dict[str, float]] = {}
    gt_coefficients = np.zeros((D, K))

    for d_idx, cname in enumerate(comp_names):
        eq_label = f"d{cname}/dt"
        terms: dict[str, float] = {}

        # Advection: coefficient -1
        advection_name = f"(u.grad){cname}"
        terms[advection_name] = -1.0

        # Laplacian terms: ν for each ∂²/∂x_i²
        for aname in axis_names:
            lap_name = f"d2{cname}/d{aname}2"
            terms[lap_name] = nu

        gt_terms[eq_label] = terms

        # Fill coefficient array
        for fname, coeff in terms.items():
            if fname in feature_names:
                gt_coefficients[d_idx, feature_names.index(fname)] = coeff

    return gt_terms, gt_coefficients


# ======================================================================
# Formatting utilities
# ======================================================================


def _format_monomial(parts: list[str]) -> str:
    """Format a monomial from a list of factor names.

    ['u'] → 'u'
    ['u', 'u'] → 'u^2'
    ['u', 'v'] → 'u*v'
    ['u', 'u', 'v'] → 'u^2*v'
    """
    from collections import Counter

    counts = Counter(parts)
    factors = []
    for name in sorted(counts.keys()):
        exp = counts[name]
        if exp == 1:
            factors.append(name)
        else:
            factors.append(f"{name}^{exp}")
    return "*".join(factors)


def get_vorticity_ns_ground_truth(
    spatial_dim: int,
    Re: float,
    feature_names: list[str],
) -> tuple[dict[str, dict[str, float]], np.ndarray]:
    """Ground-truth for the NS *vorticity* equation.

    2D: ∂ω/∂t = -(u·∇)ω + ν∇²ω
    3D: ∂ω_i/∂t = -(u·∇)ω_i + (ω·∇)u_i + ν∇²ω_i
        The (ω·∇)u term is vortex stretching (unique to 3D).

    Args:
        spatial_dim: 2 or 3.
        Re: Reynolds number.
        feature_names: From build_vorticity().

    Returns:
        gt_terms:  Dict mapping equation labels to {term: coeff} dicts.
            2D: {'domega/dt': {...}}
            3D: {'domega_x/dt': {...}, 'domega_y/dt': {...}, 'domega_z/dt': {...}}
        gt_coefficients: (N_eq, K) array.  N_eq=1 for 2D, 3 for 3D.
    """
    nu = 1.0 / Re
    K = len(feature_names)
    axis_names = _AXIS_NAMES[:spatial_dim]
    comp_names = _COMP_NAMES[:spatial_dim]

    if spatial_dim == 2:
        # --- 2D: scalar vorticity, unchanged ---
        terms: dict[str, float] = {}
        for j, (cname, aname) in enumerate(zip(comp_names, axis_names)):
            terms[f"{cname}*domega/d{aname}"] = -1.0
        for aname in axis_names:
            terms[f"d2omega/d{aname}2"] = nu

        gt_coefficients = np.zeros((1, K))
        for fname, coeff in terms.items():
            if fname in feature_names:
                gt_coefficients[0, feature_names.index(fname)] = coeff

        return {"domega/dt": terms}, gt_coefficients

    # --- 3D: vector vorticity with stretching ---
    omega_names = ["omega_x", "omega_y", "omega_z"]
    gt_terms: dict[str, dict[str, float]] = {}
    gt_coefficients = np.zeros((3, K))

    for i, oname in enumerate(omega_names):
        eq_label = f"d{oname}/dt"
        terms_i: dict[str, float] = {}

        # Advection: -1 × u_j × ∂ω_i/∂x_j
        for j in range(3):
            terms_i[f"{comp_names[j]}*d{oname}/d{axis_names[j]}"] = -1.0

        # Vortex stretching: +1 × ω_j × ∂u_i/∂x_j
        for j in range(3):
            terms_i[f"{omega_names[j]}*d{comp_names[i]}/d{axis_names[j]}"] = 1.0

        # Diffusion: ν × ∂²ω_i/∂x_j²
        for aname in axis_names:
            terms_i[f"d2{oname}/d{aname}2"] = nu

        gt_terms[eq_label] = terms_i

        for fname, coeff in terms_i.items():
            if fname in feature_names:
                gt_coefficients[i, feature_names.index(fname)] = coeff

    return gt_terms, gt_coefficients


def _deriv_sort_key(name: str) -> tuple[int, int, str]:
    """Sort derivatives by order (1st before 2nd), then by component, then axis."""
    if name.startswith("d2"):
        order = 2
    else:
        order = 1
    comp_idx = _COMP_NAMES.index(name[name.index("/") - 1]) if "/" in name else 0
    return (order, comp_idx, name)


def _deriv_sort_key_omega(name: str) -> tuple[int, str]:
    """Sort omega derivatives by order then axis."""
    if name.startswith("d2"):
        return (2, name)
    return (1, name)
