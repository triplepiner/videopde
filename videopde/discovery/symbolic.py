"""Symbolic equation formatting, analysis, and PINN residual generation.

Provides SymbolicOutput — a wrapper around DiscoveredPDE that adds:
    - to_pinn_residual(): generates a callable for PINN validation
    - compare_report(): formatted comparison table vs ground truth
    - identify_known_pde(): matches discovered equation to known forms
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from videopde.discovery.sindy import DiscoveredPDE


# Axis name labels (must match library.py)
_AXIS_NAMES = ["x", "y", "z"]
_COMP_NAMES = ["u", "v", "w"]


class SymbolicOutput:
    """Pretty-printing and analysis of a system of discovered PDEs.

    Wraps a list of DiscoveredPDE (one per velocity component) into
    a unified view for reporting, comparison, and PINN integration.

    Args:
        equations: List of DiscoveredPDE, one per velocity component.
        spatial_dim: Spatial dimensionality (2 or 3).
    """

    def __init__(
        self,
        equations: list[DiscoveredPDE],
        spatial_dim: int = 2,
    ) -> None:
        self.equations = equations
        self.spatial_dim = spatial_dim
        self.D = len(equations)

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def to_symbolic(self) -> str:
        """Full system of equations in human-readable form."""
        return "\n".join(eq.to_symbolic() for eq in self.equations)

    def to_latex(self) -> str:
        """Full system as LaTeX."""
        lines = [eq.to_latex() for eq in self.equations]
        return "\\begin{align}\n" + " \\\\\n".join(lines) + "\n\\end{align}"

    def summary(self) -> str:
        """One-line summary: method, active terms, R²."""
        parts = []
        for eq in self.equations:
            r2_str = f"{eq.r_squared:.4f}" if eq.r_squared is not None else "N/A"
            parts.append(
                f"  {eq.component_name}: {len(eq.active_terms)} terms, "
                f"R²={r2_str}"
            )
        header = f"Discovered PDE ({self.equations[0].method}):"
        return header + "\n" + "\n".join(parts)

    # ------------------------------------------------------------------
    # PINN residual generation
    # ------------------------------------------------------------------

    def to_pinn_residual(self) -> Callable:
        """Generate a callable PDE residual function for PINN validation.

        The returned function accepts a dict of tensors and returns a
        list of residual tensors (one per velocity component).

        Expected dict keys (for 2D):
            'u', 'v'                    — velocity components
            'du_dt', 'dv_dt'            — time derivatives
            'du_dx', 'du_dy', ...       — first spatial derivatives
            'd2u_dx2', 'd2u_dy2', ...   — second spatial derivatives
            'd2u_dxdy', ...             — mixed derivatives

        The function maps library feature names to dict keys:
            'du/dx'      → 'du_dx'
            'd2u/dx2'    → 'd2u_dx2'
            'd2u/dxdy'   → 'd2u_dxdy'
            '(u.grad)v'  → constructed from components
            'u^2'        → u * u
            'u*v'        → u * v
            '1'          → ones_like

        Returns:
            Callable[[dict], list[Tensor]] where Tensor can be
            numpy arrays or torch tensors.
        """
        # Pre-compute the mapping from feature index → evaluation function
        # for each equation
        equation_specs: list[list[tuple[float, str]]] = []
        for eq in self.equations:
            active_pairs = []
            for idx in eq.active_terms:
                coeff = float(eq.coefficients[idx])
                name = eq.feature_names[idx]
                active_pairs.append((coeff, name))
            equation_specs.append(active_pairs)

        spatial_dim = self.spatial_dim
        # Use actual component names from equations (e.g. 'omega'),
        # not generic _COMP_NAMES which would give 'u' for D=1.
        comp_names = [eq.component_name for eq in self.equations]
        axis_names = _AXIS_NAMES[:spatial_dim]

        def residual_fn(fields: dict) -> list:
            """Compute PDE residual: LHS - RHS for each component.

            residual_i = d(comp_i)/dt - Σ_k ξ_k * f_k(fields)

            Args:
                fields: Dict of arrays/tensors with velocity, derivatives.

            Returns:
                List of D residual arrays (same shape as input fields).
            """
            residuals = []
            for d_idx, (eq, spec) in enumerate(
                zip(self.equations, equation_specs)  # noqa: B905
            ):
                cname = comp_names[d_idx]
                lhs = fields[f"d{cname}_dt"]

                rhs = _zero_like(lhs)
                for coeff, name in spec:
                    term_val = _evaluate_term(
                        name, fields, comp_names, axis_names
                    )
                    rhs = rhs + coeff * term_val

                residuals.append(lhs - rhs)

            return residuals

        return residual_fn

    # ------------------------------------------------------------------
    # Ground-truth comparison
    # ------------------------------------------------------------------

    def compare_report(
        self,
        gt_terms: dict[str, dict[str, float]],
    ) -> str:
        """Formatted comparison table between discovered and GT equations.

        Args:
            gt_terms: Dict mapping equation labels ('du/dt', 'dv/dt')
                to dicts of {feature_name: coefficient}.

        Returns:
            Multi-line formatted string.
        """
        lines: list[str] = []
        lines.append("=" * 72)
        lines.append("  PDE Discovery Comparison Report")
        lines.append("=" * 72)

        for d_idx, eq in enumerate(self.equations):
            cname = eq.component_name
            eq_label = f"d{cname}/dt"
            gt = gt_terms.get(eq_label, {})

            lines.append(f"\n--- Equation: d{cname}/dt ---")
            lines.append(f"  Method: {eq.method}")
            if eq.r_squared is not None:
                lines.append(f"  R² = {eq.r_squared:.6f}")
            lines.append("")

            # Merge all terms (GT and discovered)
            all_terms = set(gt.keys())
            for idx in eq.active_terms:
                all_terms.add(eq.feature_names[idx])

            lines.append(
                f"  {'Term':<25s} {'GT coeff':>12s} {'Discovered':>12s} "
                f"{'Rel Error':>12s} {'Status':>10s}"
            )
            lines.append("  " + "-" * 71)

            for term in sorted(all_terms):
                gt_val = gt.get(term, 0.0)
                disc_val = 0.0
                if term in eq.feature_names:
                    idx = eq.feature_names.index(term)
                    disc_val = float(eq.coefficients[idx])

                # Status
                is_gt = abs(gt_val) > 1e-12
                is_disc = abs(disc_val) > 1e-12

                if is_gt and is_disc:
                    status = "TP"
                    rel_err = (
                        abs(disc_val - gt_val) / abs(gt_val)
                        if abs(gt_val) > 1e-12
                        else abs(disc_val)
                    )
                    err_str = f"{rel_err:.4f}"
                elif is_gt and not is_disc:
                    status = "FN (miss)"
                    err_str = "---"
                elif not is_gt and is_disc:
                    status = "FP (extra)"
                    err_str = "---"
                else:
                    continue  # both zero, skip

                lines.append(
                    f"  {term:<25s} {gt_val:>12.6f} {disc_val:>12.6f} "
                    f"{err_str:>12s} {status:>10s}"
                )

            # Summary metrics
            metrics = eq.compare_to_ground_truth(gt)
            lines.append(f"\n  Precision: {metrics['precision']:.2f}  "
                         f"Recall: {metrics['recall']:.2f}  "
                         f"F1: {metrics['f1']:.2f}")

        lines.append("\n" + "=" * 72)
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # PDE identification
    # ------------------------------------------------------------------

    def identify_known_pde(self, tolerance: float = 0.3) -> str | None:
        """Attempt to match the discovered system to a known PDE.

        Checks for:
            - Navier-Stokes (advection + Laplacian)
            - Heat equation (Laplacian only)
            - Burgers' equation (1D advection + Laplacian)
            - Advection-diffusion

        Args:
            tolerance: Relative tolerance for coefficient matching.

        Returns:
            Description string or None if no match.
        """
        if self.D < 1:
            return None

        eq0 = self.equations[0]
        active_names = {eq0.feature_names[i] for i in eq0.active_terms}
        active_coeffs = {
            eq0.feature_names[i]: float(eq0.coefficients[i])
            for i in eq0.active_terms
        }

        comp_names = _COMP_NAMES[: self.D]
        axis_names = _AXIS_NAMES[: self.spatial_dim]

        # Check for Navier-Stokes: advection + Laplacian terms
        has_advection = any(
            n.startswith("(u.grad)") for n in active_names
        )
        laplacian_names = [
            f"d2{comp_names[0]}/d{ax}2" for ax in axis_names
        ]
        has_laplacian = all(n in active_names for n in laplacian_names)

        if has_advection and has_laplacian and self.D >= 2:
            # Extract ν from Laplacian coefficient
            nu_values = []
            for n in laplacian_names:
                if n in active_coeffs:
                    nu_values.append(active_coeffs[n])
            if nu_values:
                nu_est = float(np.mean(nu_values))
                if nu_est > 0:
                    Re_est = 1.0 / nu_est
                    return f"Navier-Stokes (Re ≈ {Re_est:.0f})"

        # Check for heat equation: only Laplacian, no advection
        if has_laplacian and not has_advection:
            only_laplacian = all(
                n.startswith("d2") for n in active_names
            )
            if only_laplacian:
                nu_values = [active_coeffs[n] for n in laplacian_names
                             if n in active_coeffs]
                if nu_values:
                    kappa = float(np.mean(nu_values))
                    return f"Heat equation (κ ≈ {kappa:.4f})"

        # Check for Burgers' (1D-like): u*du/dx + Laplacian
        burgers_advection = any("*d" in n for n in active_names)
        if burgers_advection and has_laplacian:
            return "Burgers-like equation"

        return None


# ======================================================================
# Internal helpers for PINN residual evaluation
# ======================================================================


def _zero_like(x):
    """Create a zero array/tensor matching the input type."""
    try:
        import torch

        if isinstance(x, torch.Tensor):
            return torch.zeros_like(x)
    except ImportError:
        pass
    return np.zeros_like(x)


def _evaluate_term(
    name: str,
    fields: dict,
    comp_names: list[str],
    axis_names: list[str],
):
    """Evaluate a single library term from the fields dict.

    Mapping from feature names to dict keys:
        '1'           → ones_like(first field)
        'u'           → fields['u']
        'u^2'         → fields['u'] ** 2
        'u*v'         → fields['u'] * fields['v']
        'du/dx'       → fields['du_dx']
        'd2u/dx2'     → fields['d2u_dx2']
        'd2u/dxdy'    → fields['d2u_dxdy']
        '(u.grad)v'   → sum of u_j * dv_dxj for each spatial dim
    """
    # Constant
    if name == "1":
        ref = next(iter(fields.values()))
        try:
            import torch

            if isinstance(ref, torch.Tensor):
                return torch.ones_like(ref)
        except ImportError:
            pass
        return np.ones_like(ref)

    # Advection: (u.grad)comp
    if name.startswith("(u.grad)"):
        target = name[len("(u.grad)"):]
        result = _zero_like(fields[comp_names[0]])
        for j, (cj, aj) in enumerate(zip(comp_names, axis_names)):
            deriv_key = f"d{target}_d{aj}"
            if deriv_key in fields:
                result = result + fields[cj] * fields[deriv_key]
        return result

    # Mixed second derivative: d2u/dxdy → d2u_dxdy
    if name.startswith("d2") and "/" in name:
        key = name.replace("/", "_").replace("d2", "d2", 1)
        # d2u/dx2 → d2u_dx2, d2u/dxdy → d2u_dxdy
        key = name.split("/")
        lhs = key[0]  # 'd2u'
        rhs = key[1]  # 'dx2' or 'dxdy'
        dict_key = f"{lhs}_{rhs}"
        return fields[dict_key]

    # First derivative: du/dx → du_dx
    if name.startswith("d") and "/" in name:
        key = name.split("/")
        dict_key = f"{key[0]}_{key[1]}"
        return fields[dict_key]

    # Power: u^2
    if "^" in name:
        base, exp_str = name.split("^")
        exp = int(exp_str)
        return fields[base] ** exp

    # Product: u*v, u*domega/dx, etc.
    if "*" in name:
        # Split on first '*' only — second part may contain '/'
        first, rest = name.split("*", 1)
        lhs_val = fields[first]
        # The rest may be a derivative like "domega/dx" → look up as "domega_dx"
        if rest in fields:
            rhs_val = fields[rest]
        else:
            # Try converting derivative notation: domega/dx → domega_dx
            rest_key = rest.replace("/", "_")
            if rest_key in fields:
                rhs_val = fields[rest_key]
            else:
                # Recurse to handle nested terms
                rhs_val = _evaluate_term(rest, fields, comp_names, axis_names)
        return lhs_val * rhs_val

    # Simple variable: u, v, w
    if name in fields:
        return fields[name]

    raise KeyError(f"Cannot evaluate term '{name}' from fields dict. "
                   f"Available keys: {list(fields.keys())}")


# ======================================================================
# Standalone helpers (backwards compatibility with placeholder API)
# ======================================================================


def format_equation_latex(
    coefficients: np.ndarray,
    candidate_names: list[str],
    component_name: str = "u",
    threshold: float = 1e-6,
) -> str:
    """Format a discovered PDE component as a LaTeX string.

    Args:
        coefficients: (L,) coefficient vector for one velocity component.
        candidate_names: List of L candidate term names.
        component_name: Name of the velocity component ('u', 'v', or 'w').
        threshold: Minimum absolute coefficient to include.

    Returns:
        LaTeX string.
    """
    from videopde.discovery.sindy import _to_latex_term

    parts: list[str] = []
    # Sort by magnitude descending
    order = np.argsort(-np.abs(coefficients))
    for idx in order:
        c = coefficients[idx]
        if abs(c) < threshold:
            continue
        latex = _to_latex_term(candidate_names[idx])
        parts.append(f"{c:+.4f} {latex}")

    rhs = " ".join(parts) if parts else "0"
    return f"\\partial_t {component_name} = {rhs}"


def identify_known_pde(
    coefficients: np.ndarray,
    candidate_names: list[str],
    spatial_dim: int = 2,
    tolerance: float = 0.2,
) -> str | None:
    """Match discovered PDE to known forms (standalone function).

    Creates a temporary SymbolicOutput and delegates.
    """
    D = coefficients.shape[0] if coefficients.ndim > 1 else 1
    if coefficients.ndim == 1:
        coefficients = coefficients[np.newaxis, :]

    equations = []
    comp_names = _COMP_NAMES[:D]
    for d_idx in range(D):
        xi = coefficients[d_idx]
        active = [i for i, c in enumerate(xi) if abs(c) > 1e-6]
        equations.append(
            DiscoveredPDE(
                coefficients=xi,
                active_terms=active,
                feature_names=candidate_names,
                component_name=comp_names[d_idx],
            )
        )
    so = SymbolicOutput(equations, spatial_dim=spatial_dim)
    return so.identify_known_pde(tolerance=tolerance)


def compute_complexity(coefficients: np.ndarray, threshold: float = 1e-6) -> int:
    """Count the number of active terms in the discovered PDE.

    Args:
        coefficients: (D, L) coefficient matrix.
        threshold: Minimum absolute value to count as active.

    Returns:
        Total number of active terms across all components.
    """
    return int(np.sum(np.abs(coefficients) > threshold))
