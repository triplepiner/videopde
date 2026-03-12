"""Velocity field extraction from Gaussian trajectories.

Converts Lagrangian particle trajectories (from reconstruction or dummy
generation) into Eulerian gridded velocity fields suitable for SINDy.

The core algorithm is Nadaraya–Watson kernel regression:
    v(x, t) = Σ_i w_i(x, t) · v_i(t) / Σ_i w_i(x, t)
where:
    w_i(x, t) = exp(-‖x - pos_i(t)‖² / (2σ_i²))
    v_i(t) = (pos_i(t + Δt) - pos_i(t)) / Δt

The interpolation is fully vectorized using broadcasting — no Python
for-loops over grid points. For 2D with 64² grid and 200 Gaussians, this
runs in well under a second.

Dimension-agnostic: auto-detects 2D or 3D from the trajectory data and
grid_resolution config.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np

if TYPE_CHECKING:
    from videopde.config import ExtractionConfig


class VelocityFieldExtractor:
    """Extract gridded velocity fields from particle trajectories.

    Args:
        config: ExtractionConfig with grid_resolution, delta_t_frames,
            kernel_bandwidth, min_weight, and chunk_size.
    """

    def __init__(self, config: ExtractionConfig) -> None:
        self.config = config
        self.grid_resolution = tuple(config.grid_resolution)
        self.ndim = len(self.grid_resolution)
        self.delta_t_frames = config.delta_t_frames
        self.kernel_bandwidth = config.kernel_bandwidth
        self.min_weight = config.min_weight
        self.chunk_size = config.chunk_size

    # ------------------------------------------------------------------
    # Main extraction from trajectories
    # ------------------------------------------------------------------

    def extract_from_trajectories(
        self,
        positions_over_time: np.ndarray,
        scales_over_time: np.ndarray | None = None,
        domain_bounds: Sequence[tuple[float, float]] | None = None,
        dt: float = 1.0,
        periodic: bool = False,
    ) -> dict[str, np.ndarray | tuple[np.ndarray, ...]]:
        """Extract gridded velocity field from particle trajectories.

        Args:
            positions_over_time: (N, T, D) particle positions at each
                snapshot, where D is the spatial dimensionality.
            scales_over_time: (N, T, D) optional Gaussian scale parameters.
                If provided, used as per-particle kernel bandwidth (mean
                over spatial dims). Otherwise, config.kernel_bandwidth is used.
            domain_bounds: Per-dimension bounds as ((x_min, x_max), ...).
                If None, inferred from position extremes with 5% padding.
            dt: Physical time between consecutive frames. The velocity
                finite difference uses Δt = delta_t_frames * dt.
            periodic: If True, handle periodic boundary wrapping when
                computing finite-difference velocities. The period per
                dimension is (hi - lo) from domain_bounds.

        Returns:
            Dict with:
                'velocity':    (*grid_resolution, T_vel, D) gridded velocity.
                'grid_points': tuple of D 1D coordinate arrays.
                'timestamps':  (T_vel,) array of velocity timestamps.
                'weights':     (*grid_resolution, T_vel) total weight (confidence).
        """
        N, T, D = positions_over_time.shape
        delta = self.delta_t_frames

        if D != self.ndim:
            raise ValueError(
                f"Trajectory dimension D={D} does not match "
                f"grid_resolution dimensionality {self.ndim}."
            )
        if delta >= T:
            raise ValueError(
                f"delta_t_frames={delta} must be < number of timesteps T={T}."
            )

        # 2. Build the regular grid (needed before velocity computation for periodic wrapping)
        if domain_bounds is None:
            domain_bounds = self._infer_domain_bounds(positions_over_time)

        # 1. Compute per-particle velocities via finite differences
        # v_i(t) = (pos_i(t + delta) - pos_i(t)) / (delta * dt)
        delta_t_phys = delta * dt
        displacement = (
            positions_over_time[:, delta:, :] - positions_over_time[:, :T - delta, :]
        )  # (N, T_vel, D)

        # Handle periodic wrapping: use shortest-path displacement
        if periodic:
            for d in range(D):
                lo, hi = domain_bounds[d]
                period = hi - lo
                displacement[..., d] -= period * np.round(
                    displacement[..., d] / period
                )

        velocities = displacement / delta_t_phys
        T_vel = T - delta

        # Timestamps: midpoint of each finite-difference interval
        frame_times = np.arange(T) * dt
        timestamps = (frame_times[:T_vel] + frame_times[delta:]) / 2.0  # (T_vel,)
        grid_coords, grid_meshes = self._build_grid(domain_bounds)

        # Flatten grid to (G, D)
        G = int(np.prod(self.grid_resolution))
        grid_flat = np.stack(
            [m.ravel() for m in grid_meshes], axis=-1
        )  # (G, D)

        # 3. Interpolate velocities onto the grid for each timestep
        vel_grid = np.zeros((*self.grid_resolution, T_vel, D))
        weight_grid = np.zeros((*self.grid_resolution, T_vel))

        for t_idx in range(T_vel):
            pos_t = positions_over_time[:, t_idx, :]  # (N, D)
            vel_t = velocities[:, t_idx, :]  # (N, D)

            # Per-particle sigma
            if scales_over_time is not None:
                sigma = scales_over_time[:, t_idx, :].mean(axis=-1)  # (N,)
            else:
                sigma = np.full(N, self.kernel_bandwidth)  # (N,)

            # Gaussian-weighted averaging, chunked over grid points
            vel_flat, w_flat = self._interpolate_chunked(
                grid_flat, pos_t, vel_t, sigma
            )

            vel_grid[..., t_idx, :] = vel_flat.reshape(*self.grid_resolution, D)
            weight_grid[..., t_idx] = w_flat.reshape(self.grid_resolution)

        return {
            "velocity": vel_grid,
            "grid_points": grid_coords,
            "timestamps": timestamps,
            "weights": weight_grid,
        }

    # ------------------------------------------------------------------
    # Oracle extraction from ground-truth fields
    # ------------------------------------------------------------------

    def extract_from_ground_truth(
        self,
        velocity_components: Sequence[np.ndarray],
        coordinate_arrays: Sequence[np.ndarray],
        time_array: np.ndarray,
        target_resolution: Sequence[int] | None = None,
    ) -> dict[str, np.ndarray | tuple[np.ndarray, ...]]:
        """Wrap ground-truth velocity fields in the standard output format.

        This is the "oracle" extraction path for baselines — takes the raw
        simulation velocity field and packages it identically to
        extract_from_trajectories() output.

        Args:
            velocity_components: Sequence of D arrays, each (*spatial, T).
                For 2D: (u, v) where u and v are (Nx, Ny, T).
            coordinate_arrays: Sequence of D 1D arrays (x, y, [z]).
            time_array: (T,) snapshot times.
            target_resolution: If provided, regrid to this resolution.
                Otherwise, keep the original grid.

        Returns:
            Same dict format as extract_from_trajectories().
        """
        D = len(velocity_components)
        T = len(time_array)

        # Stack components: (*spatial, T, D)
        velocity = np.stack(velocity_components, axis=-1)  # (*spatial, T, D)

        coords = tuple(coordinate_arrays)

        if target_resolution is not None:
            from videopde.utils.grid import build_grid, regrid

            # Build new grid coordinates
            old_bounds = [
                (float(c[0]), float(c[-1])) for c in coordinate_arrays
            ]
            # Extend bounds slightly to cover cell centers
            for i, c in enumerate(coordinate_arrays):
                dc = c[1] - c[0] if len(c) > 1 else 1.0
                old_bounds[i] = (float(c[0] - dc / 2), float(c[-1] + dc / 2))

            new_coords_tuple, _ = build_grid(old_bounds, target_resolution)
            velocity = regrid(velocity, coords, new_coords_tuple)
            coords = new_coords_tuple

        # Confidence is 1 everywhere for ground truth
        spatial_shape = velocity.shape[:-2]
        weights = np.ones((*spatial_shape, T))

        return {
            "velocity": velocity,
            "grid_points": coords,
            "timestamps": time_array,
            "weights": weights,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _infer_domain_bounds(
        self, positions: np.ndarray
    ) -> list[tuple[float, float]]:
        """Infer domain bounds from position extremes with 5% padding.

        Args:
            positions: (N, T, D) trajectory positions.

        Returns:
            List of (min, max) per dimension.
        """
        D = positions.shape[-1]
        bounds = []
        for d in range(D):
            lo = float(positions[..., d].min())
            hi = float(positions[..., d].max())
            pad = 0.05 * (hi - lo) if hi > lo else 0.1
            bounds.append((lo - pad, hi + pad))
        return bounds

    def _build_grid(
        self, domain_bounds: Sequence[tuple[float, float]]
    ) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
        """Build regular grid from bounds and self.grid_resolution.

        Returns:
            (coord_arrays, meshgrid_arrays)
        """
        coord_arrays: list[np.ndarray] = []
        for i in range(self.ndim):
            lo, hi = domain_bounds[i]
            n = self.grid_resolution[i]
            dx = (hi - lo) / n
            coord_arrays.append(np.linspace(lo + dx / 2, hi - dx / 2, n))

        meshes = np.meshgrid(*coord_arrays, indexing="ij")
        return tuple(coord_arrays), tuple(meshes)

    def _interpolate_chunked(
        self,
        grid_flat: np.ndarray,
        positions: np.ndarray,
        velocities: np.ndarray,
        sigma: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Gaussian-weighted interpolation, chunked for memory control.

        Args:
            grid_flat: (G, D) grid point coordinates.
            positions: (N, D) particle positions at this timestep.
            velocities: (N, D) particle velocities at this timestep.
            sigma: (N,) per-particle kernel bandwidth.

        Returns:
            (vel_out, weight_out) each of shape (G, D) and (G,).
        """
        G, D = grid_flat.shape
        vel_out = np.zeros((G, D))
        weight_out = np.zeros(G)

        for start in range(0, G, self.chunk_size):
            end = min(start + self.chunk_size, G)
            g_chunk = grid_flat[start:end]  # (C, D)

            # Squared distances: (C, N)
            # diff: (C, 1, D) - (1, N, D) → (C, N, D)
            diff = g_chunk[:, None, :] - positions[None, :, :]
            dist_sq = (diff * diff).sum(axis=-1)  # (C, N)

            # Gaussian weights: (C, N)
            #   sigma is (N,), broadcast to (1, N)
            sigma_sq = (sigma * sigma)[None, :]  # (1, N)
            weights = np.exp(-dist_sq / (2.0 * sigma_sq))  # (C, N)

            # Total weight at each grid point: (C,)
            w_total = weights.sum(axis=1)  # (C,)

            # Weighted velocity: (C, N) @ (N, D) = (C, D)
            vel_weighted = weights @ velocities  # (C, D)

            # Normalize, zeroing out where weight is too low
            mask = w_total > self.min_weight
            vel_weighted[mask] /= w_total[mask, None]
            vel_weighted[~mask] = 0.0

            vel_out[start:end] = vel_weighted
            weight_out[start:end] = w_total

        return vel_out, weight_out
