"""Data loader for synthetic (and future real) datasets.

SyntheticDataset loads ground_truth.npz produced by the generation pipeline
and provides a uniform interface for downstream modules. The interface is
dimension-agnostic: for 2D data arrays are (*spatial, T) with 2 spatial dims;
3D data has 3 spatial dims but the same method signatures.

Supports both old-format NPZ files (keys: u, v, x, y, t) and new-format
(keys: velocity_0, velocity_1, coord_0, coord_1, time).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class SyntheticDataset:
    """Loads and serves ground-truth simulation data.

    Expected file: ``{data_dir}/ground_truth.npz`` containing either:
        New format: velocity_0..D-1, coord_0..D-1, time, spatial_dim, Re, nu, ...
        Old format: u, v, x, y, t, Re, nu, spatial_dim, ...
    """

    def __init__(self, data_dir: str | Path) -> None:
        """
        Args:
            data_dir: Directory containing ground_truth.npz.
        """
        from videopde.utils.synthetic_renderer import load_ground_truth

        data_dir = Path(data_dir)
        path = data_dir / "ground_truth.npz"
        if not path.exists():
            raise FileNotFoundError(f"Ground truth not found: {path}")

        data = load_ground_truth(path)

        self._velocity_components: list[np.ndarray] = data["velocity_components"]
        self._coordinates: list[np.ndarray] = data["coordinates"]
        self._time: np.ndarray = data["time"]
        self._spatial_dim: int = data["spatial_dim"]
        self._Re: float = data["Re"]
        self._nu: float = data["nu"]
        self._domain_size: float = data["domain_size"]
        self.omega: np.ndarray | None = data.get("omega")
        self.tracer: np.ndarray | None = data.get("tracer")

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def spatial_dim(self) -> int:
        """Number of spatial dimensions (2 or 3)."""
        return self._spatial_dim

    @property
    def grid_shape(self) -> tuple[int, ...]:
        """Spatial grid shape, e.g. (128, 128) for 2D or (64, 64, 64) for 3D."""
        return self._velocity_components[0].shape[:-1]

    @property
    def n_snapshots(self) -> int:
        """Number of temporal snapshots."""
        return self._velocity_components[0].shape[-1]

    @property
    def Re(self) -> float:
        """Reynolds number."""
        return self._Re

    @property
    def nu(self) -> float:
        """Kinematic viscosity (1/Re)."""
        return self._nu

    @property
    def domain_size(self) -> float:
        """Physical side length of the domain."""
        return self._domain_size

    # ------------------------------------------------------------------
    # Data access
    # ------------------------------------------------------------------

    def get_velocity_field(self) -> tuple[np.ndarray, ...]:
        """Velocity component arrays.

        Returns:
            (u, v) for 2D or (u, v, w) for 3D, each shape (*spatial, T).
        """
        return tuple(self._velocity_components)

    def get_vorticity(self) -> np.ndarray | None:
        """Vorticity array, shape (*spatial, T), or None if not available."""
        return self.omega

    def get_tracer(self) -> np.ndarray | None:
        """Passive tracer array, shape (*spatial, T), or None if not available."""
        return self.tracer

    def get_grid(self) -> tuple[np.ndarray, ...]:
        """1D coordinate arrays.

        Returns:
            (x, y) for 2D or (x, y, z) for 3D, each shape (N,).
        """
        return tuple(self._coordinates)

    def get_time(self) -> np.ndarray:
        """1D time array of shape (T,)."""
        return self._time

    def get_dx(self) -> tuple[float, ...]:
        """Grid spacing per spatial dimension."""
        return tuple(float(c[1] - c[0]) for c in self._coordinates)

    def get_ground_truth_pde(self) -> dict:
        """Description of the true PDE that generated this data.

        Returns:
            Dict with keys:
                'type':        PDE identifier string
                'Re':          Reynolds number
                'nu':          kinematic viscosity
                'terms':       list of active PDE term names
                'domain_size': physical domain extent
                'spatial_dim': number of spatial dimensions
        """
        return {
            "type": f"navier_stokes_{self._spatial_dim}d",
            "Re": self._Re,
            "nu": self._nu,
            "terms": ["advection", "diffusion"],
            "domain_size": self._domain_size,
            "spatial_dim": self._spatial_dim,
        }

    def __repr__(self) -> str:
        return (
            f"SyntheticDataset(grid={self.grid_shape}, T={self.n_snapshots}, "
            f"Re={self._Re}, dim={self._spatial_dim})"
        )
