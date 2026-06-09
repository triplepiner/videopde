"""Automatic STLSQ threshold selection via information criteria.

The standard SINDy workflow requires a hand-tuned threshold ``λ`` that
gets smaller as the smallest true coefficient gets smaller — in our NS
configs, ``λ = 0.005`` at Re=100 has to shrink to ``λ = 0.0005`` at
Re=1000.  Picking it manually is error-prone and gates Re-by-Re
campaigns on human attention.

This module sweeps ``λ`` over a log-spaced grid and selects the value
that minimises the **Bayesian Information Criterion**

    BIC(λ) = M · ln(SSE / M) + k · ln(M)

where ``M`` is the number of regression samples, ``SSE`` the
sum-of-squared residuals on the held data, and ``k`` the number of
active terms at that ``λ``.  BIC trades fit quality against model
complexity, and unlike AIC it penalises extra terms more aggressively as
``M`` grows, which matches the SINDy "parsimonious is better" preference.

The function is fully standalone — it imports only ``SINDyDiscoverer``
(no modifications) and ``numpy``.

Example
-------
    >>> from videopde.discovery.auto_threshold import auto_select_threshold
    >>> result = auto_select_threshold(theta, dudt, feature_names)
    >>> result["best_threshold"], result["best_equation"]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from videopde.discovery.sindy import DiscoveredPDE, SINDyDiscoverer


# ----------------------------------------------------------------------
# Result container
# ----------------------------------------------------------------------


@dataclass
class AutoThresholdResult:
    """Outcome of an auto-threshold sweep.

    Attributes:
        best_threshold: ``λ`` that minimised the BIC.
        best_pde: ``DiscoveredPDE`` at the best threshold.
        sweep: List of dicts ``{lambda, n_active, sse, bic, aic, r2}``
            for every value in the sweep, in order.
        criterion: Which IC was used to pick the winner ('bic' or 'aic').
    """

    best_threshold: float
    best_pde: DiscoveredPDE
    sweep: list[dict]
    criterion: str = "bic"

    def to_summary(self) -> str:
        return (
            f"auto-threshold ({self.criterion}): λ* = {self.best_threshold:.4g}"
            f"  ({len(self.best_pde.active_terms)} terms, "
            f"R² = {self.best_pde.r_squared:.6f})"
            f"   eq: {self.best_pde.to_symbolic()}"
        )


# ----------------------------------------------------------------------
# Information criteria
# ----------------------------------------------------------------------


def _sse_and_k(
    theta: np.ndarray,
    dudt: np.ndarray,
    pde: DiscoveredPDE,
) -> tuple[float, int]:
    """Compute residual SSE and active term count for a fitted PDE."""
    pred = theta @ pde.coefficients
    resid = dudt - pred
    sse = float(np.dot(resid, resid))
    k = int(len(pde.active_terms))
    return sse, k


def _bic(sse: float, k: int, M: int) -> float:
    """Bayesian Information Criterion.  k counts active terms only."""
    if sse <= 0.0:
        sse = np.finfo(float).tiny
    return M * np.log(sse / M) + k * np.log(M)


def _aic(sse: float, k: int, M: int) -> float:
    """Akaike Information Criterion (no small-sample correction)."""
    if sse <= 0.0:
        sse = np.finfo(float).tiny
    return M * np.log(sse / M) + 2 * k


# ----------------------------------------------------------------------
# Main entry
# ----------------------------------------------------------------------


def auto_select_threshold(
    theta: np.ndarray,
    dudt: np.ndarray,
    feature_names: Sequence[str],
    *,
    lambda_min: float = 1e-5,
    lambda_max: float = 1.0,
    n_lambda: int = 50,
    criterion: str = "bic",
    alpha: float = 1e-6,
    max_iter: int = 50,
    normalize: bool = False,
    component_name: str = "u",
    require_nonempty: bool = True,
    parsimony_tolerance: float = 5e-4,
) -> AutoThresholdResult:
    """Sweep STLSQ thresholds and return the BIC/AIC-optimal model.

    The sweep is log-spaced from ``lambda_min`` to ``lambda_max`` and
    runs ``SINDyDiscoverer.discover_stlsq`` independently at every
    value.  Models with zero active terms are discarded when
    ``require_nonempty`` is True (otherwise their BIC is +∞).

    Args:
        theta: ``(M, K)`` candidate library.
        dudt: ``(M,)`` time-derivative target for ONE equation.
        feature_names: K library term names.
        lambda_min, lambda_max: Threshold sweep bounds (inclusive).
        n_lambda: Number of log-spaced thresholds to try.
        criterion: 'bic' or 'aic'.
        alpha, max_iter, normalize: Passed to ``SINDyDiscoverer``.
            ``normalize=False`` is the default because the threshold
            then acts directly on physical-scale coefficients, which is
            what BIC/AIC implicitly expect — otherwise the sweep
            interacts with the column scaling in a confusing way.
        component_name: Cosmetic, used in the resulting ``DiscoveredPDE``.
        require_nonempty: If True, models with no active terms are
            ignored when picking the winner.
        parsimony_tolerance: Plateau width as a fraction of the total
            BIC range ``|max(score) - min(score)|``.  Among all models
            whose score is within ``min + tol*range``, the **largest λ
            (most parsimonious)** is returned.  This implements a
            1-SE-style preference for sparser models when the criterion
            is nearly flat over a range — a common situation in SINDy
            because adding a sub-noise-floor term gives a tiny BIC win
            at very high sample count.  Set to 0 to disable and recover
            the strict argmin behaviour.

    Returns:
        ``AutoThresholdResult`` with the optimal threshold, PDE, and
        the full sweep trace.
    """
    if criterion not in ("bic", "aic"):
        raise ValueError(f"criterion must be 'bic' or 'aic', got {criterion!r}")

    M = int(theta.shape[0])
    lambdas = np.logspace(np.log10(lambda_min), np.log10(lambda_max), n_lambda)

    sweep: list[dict] = []
    fitted: list[DiscoveredPDE] = []

    for lam in lambdas:
        disc = SINDyDiscoverer(
            threshold=float(lam),
            alpha=alpha,
            max_iter=max_iter,
            normalize=normalize,
        )
        pde = disc.discover_stlsq(
            theta, dudt, list(feature_names), component_name=component_name
        )
        sse, k = _sse_and_k(theta, dudt, pde)
        bic = _bic(sse, k, M)
        aic = _aic(sse, k, M)

        sweep.append(
            {
                "lambda": float(lam),
                "n_active": k,
                "sse": sse,
                "bic": bic,
                "aic": aic,
                "r2": pde.r_squared,
                "active_terms": [feature_names[i] for i in pde.active_terms],
            }
        )
        fitted.append(pde)

    # ----- Pick winner: largest λ within tolerance of best score -----
    scores = np.array([row[criterion] for row in sweep])
    valid_mask = np.array(
        [(row["n_active"] > 0) if require_nonempty else True for row in sweep]
    )

    if not valid_mask.any():
        # Everything was empty — fall back to strict argmin over all rows
        idx = int(np.argmin(scores))
    else:
        masked_scores = np.where(valid_mask, scores, np.inf)
        best_score = float(masked_scores.min())
        score_range = float(scores.max() - scores.min())
        # Plateau threshold: scores within tol·range of the minimum count as ties.
        tol = max(parsimony_tolerance * score_range, 0.0)
        plateau = valid_mask & (scores <= best_score + tol)
        # Among plateau models, pick the largest λ (= sparsest model).
        candidate_indices = np.where(plateau)[0]
        idx = int(candidate_indices[np.argmax(lambdas[candidate_indices])])

    best_lambda = float(lambdas[idx])
    best_pde = fitted[idx]

    return AutoThresholdResult(
        best_threshold=best_lambda,
        best_pde=best_pde,
        sweep=sweep,
        criterion=criterion,
    )
