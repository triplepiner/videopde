"""Candidate function library builder for SINDy regression.

Constructs a library matrix Theta(U) where each column is a candidate
term evaluated on the data. Candidates include:
- Polynomial terms: u, v, u^2, uv, v^2, ...
- Derivative terms: u_x, u_y, u_xx, u_xy, u_yy, ...
- Nonlinear terms: u*u_x, v*u_y, u*u_xx, ...

The library is dimension-agnostic: for spatial_dim=2 we have (u, v)
and (x, y) derivatives; for spatial_dim=3 we add w and z derivatives.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from videopde.config import DiscoveryConfig, DataConfig


class CandidateLibrary:
    """Builds the SINDy candidate function library.

    Given velocity field data U (T, *spatial, D) and its spatial/temporal
    derivatives, constructs Theta(U) matrix of shape (M, L) where
    M = number of spatiotemporal sample points and L = number of candidates.
    """

    def __init__(self, data_config: DataConfig, discovery_config: DiscoveryConfig) -> None:
        self.spatial_dim = data_config.spatial_dim
        self.library_order = discovery_config.library_order
        self.derivative_order = discovery_config.derivative_order
        self.include_nonlinear = discovery_config.include_nonlinear

        self.candidate_names: list[str] = []
        """Human-readable names for each library column (e.g., 'u*u_x', 'v_yy')."""

    def _build_polynomial_terms(
        self,
        velocity: torch.Tensor,
    ) -> list[tuple[str, torch.Tensor]]:
        """Generate polynomial terms up to library_order.

        For 2D with order=2: [1, u, v, u^2, u*v, v^2]

        Args:
            velocity: (M, D) velocity at sample points.

        Returns:
            List of (name, column_tensor) pairs.
        """
        # TODO: Enumerate all monomials of degree <= library_order
        #   in D velocity components.
        #   Use itertools.combinations_with_replacement for multi-indices.
        raise NotImplementedError

    def _build_derivative_terms(
        self,
        derivatives: dict[str, torch.Tensor],
    ) -> list[tuple[str, torch.Tensor]]:
        """Generate pure derivative terms up to derivative_order.

        For 2D with order=2: [u_x, u_y, v_x, v_y, u_xx, u_xy, u_yy, v_xx, v_xy, v_yy]

        Args:
            derivatives: Dict mapping names like 'u_x', 'u_xx' to (M,) tensors.

        Returns:
            List of (name, column_tensor) pairs.
        """
        # TODO: Collect all derivative terms from the provided dict,
        #   filtering to those within derivative_order.
        raise NotImplementedError

    def _build_nonlinear_terms(
        self,
        velocity: torch.Tensor,
        derivatives: dict[str, torch.Tensor],
    ) -> list[tuple[str, torch.Tensor]]:
        """Generate nonlinear terms: products of velocity and derivatives.

        Examples: u*u_x, v*u_y, u*v_x, v*v_y (advection terms)

        Args:
            velocity: (M, D) velocity at sample points.
            derivatives: Dict of derivative tensors.

        Returns:
            List of (name, column_tensor) pairs.
        """
        # TODO: Generate cross-products between velocity components
        #   and first-order derivative terms.
        #   For Navier-Stokes, the key terms are:
        #       u * du/dx, v * du/dy  (for the u-momentum equation)
        #       u * dv/dx, v * dv/dy  (for the v-momentum equation)
        raise NotImplementedError

    def build(
        self,
        velocity: torch.Tensor,
        derivatives: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, list[str]]:
        """Build the full candidate library matrix.

        Args:
            velocity: (M, D) velocity at sample points.
            derivatives: Dict mapping derivative names to (M,) tensors.

        Returns:
            Theta: (M, L) library matrix.
            names: List of L candidate names.
        """
        # TODO: Concatenate polynomial, derivative, and nonlinear terms:
        #   1. terms = _build_polynomial_terms(velocity)
        #   2. terms += _build_derivative_terms(derivatives)
        #   3. if include_nonlinear: terms += _build_nonlinear_terms(velocity, derivatives)
        #   4. Stack columns into Theta matrix
        #   5. Store names in self.candidate_names
        raise NotImplementedError
