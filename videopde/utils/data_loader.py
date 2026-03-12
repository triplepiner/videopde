"""Data loader for synthetic (and future real) datasets.

SyntheticDataset loads ground_truth.npz produced by the generation pipeline
and provides a uniform interface for downstream modules. The interface is
dimension-agnostic: for 2D data arrays are (*spatial, T) with 2 spatial dims;
a future 3D dataset would have 3 spatial dims but the same method signatures.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class SyntheticDataset:
    """Loads and serves ground-truth simulation data.

    Expected file: ``{data_dir}/ground_truth.npz`` containing:
        u, v      — velocity components, shape (*spatial, T)
        omega     — vorticity, shape (*spatial, T)
        tracer    — (optional) passive scalar, shape (*spatial, T)
        x, y      — 1D coordinate arrays
        t         — 1D time array (length T)
        Re, nu    — Reynolds number and viscosity (scalars)
        domain_size, spatial_dim — domain metadata
    """

    def __init__(self, data_dir: str | Path) -> None:
        """
        Args:
            data_dir: Directory containing ground_truth.npz.
        """
        data_dir = Path(data_dir)
        path = data_dir / "ground_truth.npz"
        if not path.exists():
            raise FileNotFoundError(f"Ground truth not found: {path}")

        data = np.load(path, allow_pickle=False)

        self.u: np.ndarray = data["u"]
        self.v: np.ndarray = data["v"]
        self.omega: np.ndarray = data["omega"]
        self.tracer: np.ndarray | None = data["tracer"] if "tracer" in data else None
        self._x: np.ndarray = data["x"]
        self._y: np.ndarray = data["y"]
        self._t: np.ndarray = data["t"]
        self._Re: float = float(data["Re"])
        self._nu: float = float(data["nu"])
        self._domain_size: float = float(data["domain_size"])
        self._spatial_dim: int = int(data["spatial_dim"])

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def spatial_dim(self) -> int:
        """Number of spatial dimensions (2 or 3)."""
        return self._spatial_dim

    @property
    def grid_shape(self) -> tuple[int, ...]:
        """Spatial grid shape, e.g. (128, 128) for 2D."""
        return self.u.shape[:-1]  # all dims except last (time)

    @property
    def n_snapshots(self) -> int:
        """Number of temporal snapshots."""
        return self.u.shape[-1]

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
            (u, v) for 2D, each shape (*spatial, T).
            Would be (u, v, w) for a future 3D dataset.
        """
        return (self.u, self.v)

    def get_vorticity(self) -> np.ndarray:
        """Vorticity array, shape (*spatial, T)."""
        return self.omega

    def get_tracer(self) -> np.ndarray | None:
        """Passive tracer array, shape (*spatial, T), or None if not available."""
        return self.tracer

    def get_grid(self) -> tuple[np.ndarray, ...]:
        """1D coordinate arrays.

        Returns:
            (x, y) for 2D, each shape (N,).
            Would be (x, y, z) for a future 3D dataset.
        """
        return (self._x, self._y)

    def get_time(self) -> np.ndarray:
        """1D time array of shape (T,)."""
        return self._t

    def get_dx(self) -> tuple[float, ...]:
        """Grid spacing per spatial dimension."""
        coords = self.get_grid()
        return tuple(float(c[1] - c[0]) for c in coords)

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
