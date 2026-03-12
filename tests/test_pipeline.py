"""Integration tests for the full pipeline."""

from __future__ import annotations

import pytest


class TestConfig:
    """Test suite for configuration loading."""

    def test_load_default_config(self) -> None:
        """Default config loads without errors."""
        # TODO: load_config("configs/default.yaml")
        #       Assert all fields have expected defaults
        pass

    def test_load_re_override(self) -> None:
        """Re-specific config correctly overrides Reynolds number."""
        # TODO: load_config("configs/synthetic_re500.yaml")
        #       Assert config.data.reynolds_number == 500.0
        pass

    def test_save_and_reload(self, tmp_path) -> None:
        """Config survives save/load roundtrip."""
        # TODO: Create config, save_config, load_config
        #       Assert all fields match
        pass

    def test_spatial_dim_propagation(self) -> None:
        """spatial_dim in DataConfig is accessible from PipelineConfig."""
        # TODO: Assert config.data.spatial_dim == 2
        pass


class TestPipelineSmoke:
    """Smoke tests for pipeline stages (with tiny data)."""

    @pytest.mark.slow
    def test_ns_solver_runs(self) -> None:
        """NS solver produces output with correct shapes."""
        # TODO: Run NavierStokesSolver on 16x16 grid for 5 steps
        #       Assert output arrays have correct shapes
        pass

    @pytest.mark.slow
    def test_derivatives_computed(self) -> None:
        """Derivative computation produces all expected keys."""
        # TODO: compute_all_derivatives on mock data
        #       Assert 'u_x', 'u_y', 'u_xx', 'u_t' etc. in output
        pass

    @pytest.mark.slow
    def test_library_build_and_sindy_fit(self) -> None:
        """Library + SINDy pipeline runs end-to-end on tiny data."""
        # TODO: Generate tiny synthetic data -> compute derivatives ->
        #       build library -> fit SINDy -> get equations
        pass
