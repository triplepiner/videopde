"""SINDy sparse regression for PDE discovery.

Implements Sequential Thresholded Least Squares (STLSQ) to find
sparse coefficient vectors xi such that:

    dU/dt = Theta(U) @ xi

where Theta(U) is the candidate library and xi has mostly zero entries,
identifying the active PDE terms.

Wraps pysindy for standard functionality, with custom extensions for
multi-component PDEs and stability selection.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import numpy as np

if TYPE_CHECKING:
    from videopde.config import DiscoveryConfig


class SINDyRegressor:
    """Sparse regression for discovering PDE coefficients.

    Solves: dU/dt ≈ Theta(U) @ xi
    using STLSQ (iterative hard thresholding + ridge regression).
    """

    def __init__(self, config: DiscoveryConfig) -> None:
        self.config = config
        self.threshold = config.threshold
        self.max_iter = config.max_iter
        self.alpha = config.alpha
        self.normalize_columns = config.normalize_columns

        self.coefficients_: np.ndarray | None = None
        """(D, L) discovered coefficient matrix after fitting."""

        self.active_terms_: list[list[int]] | None = None
        """Indices of nonzero terms per velocity component after fitting."""

    def fit(
        self,
        theta: np.ndarray,
        dt_u: np.ndarray,
        candidate_names: list[str] | None = None,
    ) -> None:
        """Fit sparse coefficients via STLSQ.

        Args:
            theta: (M, L) candidate library matrix.
            dt_u: (M, D) time derivative of velocity at sample points.
            candidate_names: Optional list of L candidate names for reporting.
        """
        # TODO: Implement STLSQ:
        #   1. Optionally normalize columns: theta_norm = theta / ||theta_col||
        #   2. Initialize xi via ridge regression: xi = (Theta^T Theta + alpha*I)^{-1} Theta^T dU/dt
        #   3. Iterate:
        #       a. Threshold: set |xi_j| < threshold to zero
        #       b. Re-fit nonzero entries via ridge regression on active columns
        #       c. Repeat until convergence or max_iter
        #   4. Store self.coefficients_ and self.active_terms_
        #
        # Alternatively, use pysindy.STLSQ as backend:
        #   import pysindy as ps
        #   optimizer = ps.STLSQ(threshold=self.threshold, alpha=self.alpha, max_iter=self.max_iter)
        raise NotImplementedError

    def score(self, theta: np.ndarray, dt_u: np.ndarray) -> float:
        """Compute R^2 score of the discovered model.

        Args:
            theta: (M, L) library matrix (can be validation data).
            dt_u: (M, D) true time derivatives.

        Returns:
            R^2 coefficient of determination.
        """
        # TODO: predicted = theta @ self.coefficients_.T
        #       return 1 - ||dt_u - predicted||^2 / ||dt_u - mean(dt_u)||^2
        raise NotImplementedError

    def get_equation_strings(self, candidate_names: list[str]) -> list[str]:
        """Format discovered equations as human-readable strings.

        Args:
            candidate_names: List of L candidate term names.

        Returns:
            List of D equation strings (one per velocity component).
        """
        # TODO: For each component d:
        #   equation = "du_d/dt = " + " + ".join(
        #       f"{coeff:.4f} * {name}" for name, coeff in active_terms
        #   )
        raise NotImplementedError


def subsample_data(
    theta: np.ndarray,
    dt_u: np.ndarray,
    num_samples: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Randomly subsample spatiotemporal points for regression.

    Args:
        theta: (M, L) full library matrix.
        dt_u: (M, D) full time derivative matrix.
        num_samples: Number of points to keep.
        seed: Random seed.

    Returns:
        Subsampled (num_samples, L) and (num_samples, D) arrays.
    """
    # TODO: rng = np.random.default_rng(seed)
    #       idx = rng.choice(M, size=min(num_samples, M), replace=False)
    #       return theta[idx], dt_u[idx]
    raise NotImplementedError
