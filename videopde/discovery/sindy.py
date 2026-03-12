"""SINDy sparse regression for PDE discovery.

Provides three discovery methods:
    1. STLSQ — Sequential Thresholded Least Squares (standard SINDy)
    2. Weak-form SINDy — integration by parts against test functions
    3. Ensemble SINDy — bagged STLSQ for confidence intervals

All methods return a DiscoveredPDE dataclass that stores sparse
coefficients, active terms, and provides symbolic formatting and
ground-truth comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from videopde.utils.derivatives import FiniteDifferenceOperators


# ======================================================================
# Result dataclass
# ======================================================================


@dataclass
class DiscoveredPDE:
    """Result of SINDy discovery for one velocity component.

    Attributes:
        coefficients: (K,) sparse coefficient vector.
        active_terms: List of indices of nonzero terms.
        feature_names: All K candidate term names.
        component_name: Which velocity component ('u', 'v', 'w').
        method: Discovery method used ('stlsq', 'weak', 'ensemble').
        confidence: Optional ensemble statistics.
        r_squared: R² score of the fit.
    """

    coefficients: np.ndarray
    active_terms: list[int]
    feature_names: list[str]
    component_name: str = "u"
    method: str = "stlsq"
    confidence: dict | None = None
    r_squared: float | None = None

    def to_symbolic(self) -> str:
        """Human-readable equation string.

        Returns:
            e.g. "du/dt = -1.0000*(u.grad)u + 0.0100*d2u/dx2 + 0.0100*d2u/dy2"
        """
        parts: list[str] = []
        for idx in self.active_terms:
            coeff = self.coefficients[idx]
            name = self.feature_names[idx]
            parts.append(f"{coeff:+.4f}*{name}")
        rhs = " ".join(parts) if parts else "0"
        return f"d{self.component_name}/dt = {rhs}"

    def to_latex(self) -> str:
        """LaTeX-formatted equation string.

        Returns:
            e.g. "\\partial_t u = -1.00 (\\mathbf{u} \\cdot \\nabla) u
                   + 0.01 \\partial_{xx} u + 0.01 \\partial_{yy} u"
        """
        parts: list[str] = []
        for idx in self.active_terms:
            coeff = self.coefficients[idx]
            name = self.feature_names[idx]
            latex_name = _to_latex_term(name)
            parts.append(f"{coeff:+.4f} {latex_name}")
        rhs = " ".join(parts) if parts else "0"
        return f"\\partial_t {self.component_name} = {rhs}"

    def compare_to_ground_truth(
        self,
        gt_terms: dict[str, float],
    ) -> dict[str, float | dict]:
        """Compare discovered equation to known ground truth.

        Args:
            gt_terms: Dict mapping feature names to true coefficients.

        Returns:
            Dict with 'precision', 'recall', 'f1', 'per_term_error'.
        """
        gt_set = set(gt_terms.keys())
        discovered_set = {self.feature_names[i] for i in self.active_terms}

        tp = len(gt_set & discovered_set)
        fp = len(discovered_set - gt_set)
        fn = len(gt_set - discovered_set)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        # Per-term coefficient relative error (only for true positives)
        per_term: dict[str, float] = {}
        for name in gt_set & discovered_set:
            idx = self.feature_names.index(name)
            gt_val = gt_terms[name]
            pred_val = self.coefficients[idx]
            if abs(gt_val) > 1e-12:
                per_term[name] = abs(pred_val - gt_val) / abs(gt_val)
            else:
                per_term[name] = abs(pred_val)

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "true_positives": list(gt_set & discovered_set),
            "false_positives": list(discovered_set - gt_set),
            "false_negatives": list(gt_set - discovered_set),
            "per_term_error": per_term,
        }


# ======================================================================
# SINDy discoverer
# ======================================================================


class SINDyDiscoverer:
    """PDE discovery via sparse regression.

    Args:
        threshold: STLSQ sparsity threshold.
        max_iter: Maximum STLSQ iterations.
        alpha: Ridge regularization coefficient.
        normalize: Normalize library columns before regression.
    """

    def __init__(
        self,
        threshold: float = 0.1,
        max_iter: int = 50,
        alpha: float = 0.05,
        normalize: bool = True,
    ) -> None:
        self.threshold = threshold
        self.max_iter = max_iter
        self.alpha = alpha
        self.normalize = normalize

    # ------------------------------------------------------------------
    # METHOD 1: STLSQ
    # ------------------------------------------------------------------

    def discover_stlsq(
        self,
        theta: np.ndarray,
        dudt_component: np.ndarray,
        feature_names: list[str],
        component_name: str = "u",
    ) -> DiscoveredPDE:
        """Standard STLSQ sparse regression.

        Solves Θξ = du/dt iteratively:
            1. Initial ridge regression fit
            2. Zero out |ξ_i| < threshold
            3. Refit on active columns only
            4. Repeat until convergence or max_iter

        Args:
            theta: (M, K) library matrix.
            dudt_component: (M,) time derivative for one component.
            feature_names: K term names.
            component_name: 'u', 'v', or 'w'.

        Returns:
            DiscoveredPDE with sparse coefficients.
        """
        xi, norms = self._stlsq_solve(theta, dudt_component)

        active = [i for i, c in enumerate(xi) if abs(c) > 1e-12]
        r2 = self._r_squared(theta, dudt_component, xi)

        return DiscoveredPDE(
            coefficients=xi,
            active_terms=active,
            feature_names=feature_names,
            component_name=component_name,
            method="stlsq",
            r_squared=r2,
        )

    def _stlsq_solve(
        self,
        theta: np.ndarray,
        rhs: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Core STLSQ loop.

        Returns:
            (xi, norms) — coefficient vector (K,) and column norms
            used for normalization (or None if not normalized).
        """
        M, K = theta.shape
        rhs = rhs.ravel()

        # Optional column normalization
        norms: np.ndarray | None = None
        theta_work = theta.copy()
        if self.normalize:
            norms = np.linalg.norm(theta_work, axis=0)
            norms = np.where(norms < 1e-12, 1.0, norms)
            theta_work = theta_work / norms

        # Initial ridge regression
        xi = self._ridge_solve(theta_work, rhs)

        for _ in range(self.max_iter):
            # Threshold small coefficients
            small = np.abs(xi) < self.threshold
            if not np.any(small & (xi != 0)):
                break  # converged — nothing new to zero
            xi[small] = 0.0

            # Refit on active columns
            active = np.where(xi != 0)[0]
            if len(active) == 0:
                break
            xi_active = self._ridge_solve(theta_work[:, active], rhs)
            xi = np.zeros(K)
            xi[active] = xi_active

        # Un-normalize coefficients
        if norms is not None:
            xi = xi / norms

        return xi, norms

    def _ridge_solve(
        self, A: np.ndarray, b: np.ndarray
    ) -> np.ndarray:
        """Solve Ax = b with ridge regularization.

        x = (A^T A + αI)^{-1} A^T b
        """
        K = A.shape[1]
        AtA = A.T @ A + self.alpha * np.eye(K)
        Atb = A.T @ b
        return np.linalg.solve(AtA, Atb)

    # ------------------------------------------------------------------
    # METHOD 2: Weak-form SINDy
    # ------------------------------------------------------------------

    def discover_weak_sindy(
        self,
        velocity_field: np.ndarray,
        grid_spacings: Sequence[float],
        dt: float,
        feature_names: list[str],
        component_idx: int = 0,
        component_name: str = "u",
        num_test_functions: int = 200,
        sigma_x_frac: float = 0.1,
        sigma_t_frac: float = 0.1,
        seed: int = 42,
    ) -> DiscoveredPDE:
        """Weak-form SINDy: integrates PDE against smooth test functions.

        Transfers derivatives from noisy data onto known test functions
        via integration by parts, yielding a denoised regression problem.

        For the PDE  ∂u/∂t = Σ_k ξ_k f_k(u, ∇u, ...):

            ∫ φ ∂u/∂t dx dt = Σ_k ξ_k ∫ φ f_k dx dt

        The LHS uses integration by parts in time:
            ∫ φ ∂u/∂t = -∫ (∂φ/∂t) u   (boundary terms vanish for
                                          compactly-supported φ)

        Args:
            velocity_field: (*spatial, T, D) velocity data.
            grid_spacings: (dx, dy, ...) spatial grid spacings.
            dt: Time step between frames.
            feature_names: Library term names (must match build() output).
            component_idx: Which velocity component to discover.
            component_name: Name of that component.
            num_test_functions: Number of random test functions.
            sigma_x_frac: Test function spatial width as fraction of domain.
            sigma_t_frac: Test function temporal width as fraction of duration.
            seed: Random seed.

        Returns:
            DiscoveredPDE from weak-form regression.
        """
        spatial_dim = len(grid_spacings)
        spatial_shape = velocity_field.shape[:spatial_dim]
        T = velocity_field.shape[spatial_dim]
        D = velocity_field.shape[-1]

        rng = np.random.default_rng(seed)

        # Domain extents
        spatial_extents = [
            n * dx for n, dx in zip(spatial_shape, grid_spacings)
        ]
        temporal_extent = T * dt

        sigma_x = [sigma_x_frac * L for L in spatial_extents]
        sigma_t = sigma_t_frac * temporal_extent

        # Build the standard library on the full field to get columns
        from videopde.discovery.library import CandidateLibrary

        lib = CandidateLibrary(
            poly_degree=2,
            deriv_order=2,
            include_advection=True,
            spatial_dim=spatial_dim,
        )
        theta_full, dudt_full, fn = lib.build(
            {"velocity": velocity_field, "dt": dt},
            grid_spacings,
        )
        # theta_full: (M, K), dudt_full: (M, D)
        # M = prod(spatial) * T_inner where T_inner = T - 2

        T_inner = T - 2
        M_spatial = int(np.prod(spatial_shape))
        K = theta_full.shape[1]

        # Reshape to (*spatial, T_inner, K) and (*spatial, T_inner)
        theta_grid = theta_full.reshape(*spatial_shape, T_inner, K)
        dudt_grid = dudt_full[:, component_idx].reshape(
            *spatial_shape, T_inner
        )

        # Spatial coordinates (cell centers)
        coords = [
            np.linspace(0.5 * dx, (n - 0.5) * dx, n)
            for n, dx in zip(spatial_shape, grid_spacings)
        ]
        t_coords = np.linspace(dt, (T_inner) * dt, T_inner)  # interior times

        # Meshgrid for all points
        all_coords = coords + [t_coords]
        meshes = np.meshgrid(*all_coords, indexing="ij")  # each (*spatial, T_inner)

        # Cell volume for quadrature
        cell_vol = float(np.prod(grid_spacings)) * dt

        # Generate random test function centers
        weak_theta = np.zeros((num_test_functions, K))
        weak_rhs = np.zeros(num_test_functions)

        for k_tf in range(num_test_functions):
            # Random center
            center_x = [
                rng.uniform(0.2 * L, 0.8 * L) for L in spatial_extents
            ]
            center_t = rng.uniform(0.2 * temporal_extent, 0.8 * temporal_extent)

            # Evaluate test function φ on grid
            exponent = np.zeros(spatial_shape + (T_inner,))
            for dim_i in range(spatial_dim):
                exponent = exponent - (
                    (meshes[dim_i] - center_x[dim_i]) ** 2
                    / (2.0 * sigma_x[dim_i] ** 2)
                )
            exponent = exponent - (meshes[-1] - center_t) ** 2 / (
                2.0 * sigma_t**2
            )
            phi = np.exp(exponent)  # (*spatial, T_inner)

            # ∂φ/∂t for integration by parts
            dphi_dt = (
                -(meshes[-1] - center_t) / (sigma_t**2)
            ) * phi

            # Weak-form RHS: -∫ (∂φ/∂t) u dx dt  (integration by parts)
            u_field = velocity_field[..., 1:-1, component_idx]  # (*spatial, T_inner)
            weak_rhs[k_tf] = -np.sum(dphi_dt * u_field) * cell_vol

            # Weak-form library: ∫ φ f_k dx dt for each term k
            for j in range(K):
                lib_col = theta_grid[..., j]  # (*spatial, T_inner)
                weak_theta[k_tf, j] = np.sum(phi * lib_col) * cell_vol

        # Solve with STLSQ on weak-form system
        xi, _ = self._stlsq_solve(weak_theta, weak_rhs)

        active = [i for i, c in enumerate(xi) if abs(c) > 1e-12]
        r2 = self._r_squared(weak_theta, weak_rhs, xi)

        return DiscoveredPDE(
            coefficients=xi,
            active_terms=active,
            feature_names=fn,
            component_name=component_name,
            method="weak",
            r_squared=r2,
        )

    # ------------------------------------------------------------------
    # METHOD 3: Ensemble SINDy
    # ------------------------------------------------------------------

    def discover_ensemble(
        self,
        theta: np.ndarray,
        dudt_component: np.ndarray,
        feature_names: list[str],
        component_name: str = "u",
        n_models: int = 100,
        subsample_fraction: float = 0.6,
        inclusion_threshold: float = 0.5,
        seed: int = 42,
    ) -> DiscoveredPDE:
        """Ensemble SINDy with bagged STLSQ for confidence intervals.

        1. For each model: subsample rows, run STLSQ, record results.
        2. Compute per-term inclusion probability and coefficient stats.
        3. Final model: include terms with P(inclusion) > threshold.

        Args:
            theta: (M, K) library matrix.
            dudt_component: (M,) time derivative for one component.
            feature_names: K term names.
            component_name: 'u', 'v', or 'w'.
            n_models: Number of bootstrap models.
            subsample_fraction: Fraction of rows to sample each model.
            inclusion_threshold: Minimum inclusion probability to keep.
            seed: Random seed.

        Returns:
            DiscoveredPDE with ensemble confidence statistics.
        """
        M, K = theta.shape
        rng = np.random.default_rng(seed)
        n_sub = max(1, int(M * subsample_fraction))

        # Collect results from each model
        all_xi = np.zeros((n_models, K))
        all_active = np.zeros((n_models, K), dtype=bool)

        for i in range(n_models):
            idx = rng.choice(M, size=n_sub, replace=False)
            xi_i, _ = self._stlsq_solve(theta[idx], dudt_component[idx])
            all_xi[i] = xi_i
            all_active[i] = np.abs(xi_i) > 1e-12

        # Inclusion probability
        inclusion_prob = all_active.mean(axis=0)  # (K,)

        # Coefficient statistics (over models where term was active)
        coeff_mean = np.zeros(K)
        coeff_std = np.zeros(K)
        for j in range(K):
            active_mask = all_active[:, j]
            if active_mask.sum() > 0:
                coeff_mean[j] = all_xi[active_mask, j].mean()
                coeff_std[j] = all_xi[active_mask, j].std()

        # Final model: include terms with high enough inclusion probability
        final_active = np.where(inclusion_prob >= inclusion_threshold)[0]

        # Refit on full data with only final active terms
        final_xi = np.zeros(K)
        if len(final_active) > 0:
            xi_final = self._ridge_solve(
                theta[:, final_active], dudt_component.ravel()
            )
            final_xi[final_active] = xi_final

        active_list = [int(i) for i in final_active]
        r2 = self._r_squared(theta, dudt_component, final_xi)

        confidence = {
            "inclusion_probability": inclusion_prob,
            "coefficient_mean": coeff_mean,
            "coefficient_std": coeff_std,
            "n_models": n_models,
        }

        return DiscoveredPDE(
            coefficients=final_xi,
            active_terms=active_list,
            feature_names=feature_names,
            component_name=component_name,
            method="ensemble",
            confidence=confidence,
            r_squared=r2,
        )

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _r_squared(
        theta: np.ndarray, rhs: np.ndarray, xi: np.ndarray
    ) -> float:
        """R² coefficient of determination."""
        rhs = rhs.ravel()
        predicted = theta @ xi
        ss_res = float(np.sum((rhs - predicted) ** 2))
        ss_tot = float(np.sum((rhs - rhs.mean()) ** 2))
        if ss_tot < 1e-12:
            return 1.0 if ss_res < 1e-12 else 0.0
        return 1.0 - ss_res / ss_tot


def subsample_data(
    theta: np.ndarray,
    dudt: np.ndarray,
    num_samples: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Randomly subsample spatiotemporal points for regression.

    Args:
        theta: (M, K) full library matrix.
        dudt: (M, D) full time derivative matrix.
        num_samples: Number of points to keep.
        seed: Random seed.

    Returns:
        Subsampled (num_samples, K) and (num_samples, D) arrays.
    """
    M = theta.shape[0]
    rng = np.random.default_rng(seed)
    n = min(num_samples, M)
    idx = rng.choice(M, size=n, replace=False)
    return theta[idx], dudt[idx]


# ======================================================================
# LaTeX helpers
# ======================================================================


def _to_latex_term(name: str) -> str:
    """Convert a feature name to LaTeX notation.

    Examples:
        'u'           → 'u'
        'u^2'         → 'u^{2}'
        'u*v'         → 'u v'
        'du/dx'       → '\\partial_x u'
        'd2u/dx2'     → '\\partial_{xx} u'
        'd2u/dxdy'    → '\\partial_{xy} u'
        '(u.grad)u'   → '(\\mathbf{u} \\cdot \\nabla) u'
        '1'           → '1'
    """
    # Advection terms
    if name.startswith("(u.grad)"):
        comp = name[len("(u.grad)"):]
        return f"(\\mathbf{{u}} \\cdot \\nabla) {comp}"

    # Mixed second derivatives: d2u/dxdy
    if name.startswith("d2") and "/" in name:
        parts = name.split("/")
        comp = parts[0][2:]  # strip 'd2'
        axes_part = parts[1]  # e.g. 'dxdy' or 'dx2'
        if axes_part.endswith("2"):
            ax = axes_part[1:-1]  # 'x'
            return f"\\partial_{{{ax}{ax}}} {comp}"
        else:
            # mixed: 'dxdy' → axes 'x', 'y'
            axes_str = axes_part[1:]  # strip leading 'd' → 'xdy'
            axes_str = axes_str.replace("d", "")  # 'xy'
            return f"\\partial_{{{axes_str}}} {comp}"

    # First derivatives: du/dx
    if name.startswith("d") and "/" in name:
        parts = name.split("/")
        comp = parts[0][1:]  # strip 'd'
        ax = parts[1][1:]  # strip 'd'
        return f"\\partial_{{{ax}}} {comp}"

    # Powers: u^2 → u^{2}
    if "^" in name:
        return name.replace("^", "^{") + "}"

    # Products: u*v → u v
    if "*" in name:
        return name.replace("*", " ")

    return name
