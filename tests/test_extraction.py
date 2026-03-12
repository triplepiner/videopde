"""Tests for velocity field extraction."""

from __future__ import annotations

import pytest
import torch


class TestVelocityExtractor:
    """Test suite for Gaussian-to-grid velocity extraction."""

    def test_compute_gaussian_velocities_shape(self) -> None:
        """Velocity output shape matches input Gaussian count and spatial dim."""
        # TODO: Create mock Gaussian means at t0 and t1
        #       Assert output shape is (N, D)
        pass

    def test_compute_gaussian_velocities_value(self) -> None:
        """Velocity = (means_t1 - means_t0) / dt for simple translation."""
        # TODO: Set means_t1 = means_t0 + constant_velocity * dt
        #       Assert computed velocities match constant_velocity
        pass

    def test_splat_to_grid_shape(self) -> None:
        """Grid output has correct spatial resolution and dimension."""
        # TODO: Assert output shape is (*grid_resolution, D)
        pass

    def test_splat_to_grid_single_gaussian(self) -> None:
        """Single Gaussian at grid center produces peaked velocity at center."""
        # TODO: Place one Gaussian at domain center with known velocity
        #       Assert peak velocity is near the center of the grid
        pass

    def test_extract_sequence_shape(self) -> None:
        """Full extraction produces (T-1, *grid_resolution, D) output."""
        # TODO: Assert temporal dimension is T-1
        pass

    def test_dimension_agnostic_3d(self) -> None:
        """Extraction works for 3D spatial fields."""
        # TODO: Configure spatial_dim=3, grid_resolution=(16, 16, 16)
        #       Assert output shape is (T-1, 16, 16, 16, 3)
        pass
