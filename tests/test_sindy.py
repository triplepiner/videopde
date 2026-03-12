"""Tests for SINDy sparse regression and library building."""

from __future__ import annotations

import pytest
import numpy as np


class TestCandidateLibrary:
    """Test suite for the candidate function library."""

    def test_library_shape(self) -> None:
        """Library matrix has shape (M, L) where L = number of candidates."""
        # TODO: Build library from mock velocity + derivatives
        #       Assert theta.shape == (M, expected_L)
        pass

    def test_constant_term_included(self) -> None:
        """Library includes a constant (ones) column."""
        # TODO: Assert first column is all ones (bias term)
        pass

    def test_polynomial_terms_count(self) -> None:
        """Correct number of polynomial terms for given order.

        For D=2, order=2: 1 + 2 + 3 = 6 terms (1, u, v, u^2, uv, v^2).
        """
        # TODO: Count polynomial terms and compare to expected
        pass

    def test_nonlinear_terms_included(self) -> None:
        """Nonlinear advection terms (u*u_x, etc.) are in the library."""
        # TODO: Build with include_nonlinear=True
        #       Assert 'u*u_x' in candidate_names
        pass

    def test_candidate_names_match_columns(self) -> None:
        """Number of candidate names equals number of library columns."""
        # TODO: Assert len(names) == theta.shape[1]
        pass


class TestSINDyRegressor:
    """Test suite for sparse regression."""

    def test_recover_known_equation(self) -> None:
        """SINDy recovers a known linear equation from clean data.

        Test: du/dt = -0.5 * u (exponential decay)
        """
        # TODO: Generate data from du/dt = -0.5*u
        #       Fit SINDy, assert recovered coefficient ≈ -0.5
        pass

    def test_sparsity(self) -> None:
        """Most coefficients are zero (sparse solution)."""
        # TODO: Fit on data with known sparse PDE
        #       Assert number of nonzero coeffs << total library size
        pass

    def test_score_perfect_data(self) -> None:
        """R^2 score is near 1.0 for noise-free data matching the library."""
        # TODO: Generate perfect data, fit, assert R2 > 0.99
        pass

    def test_equation_strings_format(self) -> None:
        """Equation strings have correct format."""
        # TODO: Assert output contains 'du/dt =' or similar prefix
        pass


class TestSubsampling:
    """Test suite for data subsampling."""

    def test_subsample_size(self) -> None:
        """Subsampled arrays have requested number of rows."""
        # TODO: Assert output shape[0] == num_samples
        pass

    def test_subsample_deterministic(self) -> None:
        """Same seed produces same subsample."""
        # TODO: Run twice with same seed, assert arrays equal
        pass
