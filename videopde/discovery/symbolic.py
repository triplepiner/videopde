"""Symbolic equation formatting and analysis.

Converts sparse coefficient vectors + candidate names into LaTeX-formatted
equations and performs basic symbolic analysis (identifying known PDE forms).
"""

from __future__ import annotations

import numpy as np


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
        LaTeX string, e.g., "\\partial_t u = -1.0 u \\partial_x u + 0.01 \\nabla^2 u"
    """
    # TODO: Implement LaTeX formatting:
    #   1. Filter terms with |coeff| > threshold
    #   2. Sort by absolute coefficient magnitude (descending)
    #   3. Convert candidate names to LaTeX (e.g., 'u_xx' -> '\\partial_{xx} u')
    #   4. Combine: "\\partial_t {component} = {sum of terms}"
    raise NotImplementedError


def identify_known_pde(
    coefficients: np.ndarray,
    candidate_names: list[str],
    spatial_dim: int = 2,
    tolerance: float = 0.2,
) -> str | None:
    """Attempt to match discovered PDE to known forms.

    Known PDEs:
    - Navier-Stokes: du/dt = -u*du/dx - v*du/dy + nu*(u_xx + u_yy)
    - Heat equation: du/dt = kappa*(u_xx + u_yy)
    - Burgers' equation: du/dt = -u*du/dx + nu*u_xx
    - Advection-diffusion: du/dt = -c*du/dx + kappa*u_xx

    Args:
        coefficients: (D, L) coefficient matrix.
        candidate_names: List of L candidate term names.
        spatial_dim: Number of spatial dimensions.
        tolerance: Relative tolerance for coefficient matching.

    Returns:
        Name of the matched PDE (e.g., "Navier-Stokes (Re≈100)") or None.
    """
    # TODO: Implement PDE identification:
    #   1. Extract active terms and their coefficients
    #   2. Check if active terms match known PDE templates
    #   3. Estimate physical parameters (e.g., nu = coefficient of Laplacian term)
    #   4. Return matched PDE name with estimated parameters
    raise NotImplementedError


def compute_complexity(coefficients: np.ndarray, threshold: float = 1e-6) -> int:
    """Count the number of active terms in the discovered PDE.

    Args:
        coefficients: (D, L) coefficient matrix.
        threshold: Minimum absolute value to count as active.

    Returns:
        Total number of active terms across all components.
    """
    # TODO: return np.sum(np.abs(coefficients) > threshold)
    raise NotImplementedError
