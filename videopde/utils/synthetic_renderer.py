"""Passive tracer advection and synthetic multi-view rendering.

Provides:
    SpectralTracerSolver — advects a passive scalar c(x,y,t) by a given
        velocity field: ∂c/∂t + u·∇c = κ∇²c, solved spectrally.
    SyntheticRenderer — converts fields (vorticity, tracer, velocity magnitude)
        to colormap images and saves them as PNG sequences simulating
        multi-view observations.

For the 2D case, "multi-view" is approximated by:
    (a) different field representations / colormaps
    (b) slight geometric augmentations (rotation)
    (c) additive sensor noise
In the actual 3D pipeline, these would be replaced by real camera projections.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import matplotlib
import numpy as np
from PIL import Image


class SpectralTracerSolver:
    """Spectral solver for passive scalar advection-diffusion.

    ∂c/∂t + u·∇c = κ∇²c

    The velocity field is provided as snapshots; between snapshots the
    velocity is linearly interpolated and sub-stepped with RK4.
    """

    def __init__(
        self,
        N: int,
        domain_size: float = 2 * np.pi,
        kappa: float = 0.001,
    ) -> None:
        """
        Args:
            N: Grid resolution (must match velocity field grid).
            domain_size: Physical side length of the periodic domain.
            kappa: Scalar diffusivity.
        """
        self.N = N
        self.L = domain_size
        self.dx = domain_size / N
        self.kappa = kappa

        # Wavenumbers (same convention as SpectralNSSolver)
        k = np.fft.fftfreq(N, d=1.0 / N)
        self.kx, self.ky = np.meshgrid(k, k, indexing="ij")
        self.k_sq = self.kx**2 + self.ky**2

        # 2/3 dealiasing mask
        kmax = N // 3
        mask_1d = np.abs(k) <= kmax
        self.dealias = mask_1d[:, None] & mask_1d[None, :]

    def _rhs(
        self,
        c_hat: np.ndarray,
        u: np.ndarray,
        v: np.ndarray,
    ) -> np.ndarray:
        """RHS of the tracer equation in Fourier space.

        dc_hat/dt = -FFT(u * ∂c/∂x + v * ∂c/∂y) - κ k² c_hat
        """
        c_hat_d = c_hat * self.dealias
        cx = np.fft.ifft2(1j * self.kx * c_hat_d).real
        cy = np.fft.ifft2(1j * self.ky * c_hat_d).real
        advection_hat = np.fft.fft2(u * cx + v * cy)
        diffusion_hat = -self.kappa * self.k_sq * c_hat
        return -advection_hat + diffusion_hat

    def solve(
        self,
        u_snapshots: np.ndarray,
        v_snapshots: np.ndarray,
        t_snapshots: np.ndarray,
        c0: np.ndarray | Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    ) -> np.ndarray:
        """Advect tracer through saved velocity snapshots.

        Args:
            u_snapshots: (N, N, T) x-velocity at snapshot times.
            v_snapshots: (N, N, T) y-velocity at snapshot times.
            t_snapshots: (T,) snapshot times.
            c0: Initial tracer (N, N), or callable (X, Y) -> c0, or None
                for default (smooth periodic pattern).

        Returns:
            (N, N, T) tracer concentration at each snapshot time.
        """
        N = self.N
        T = len(t_snapshots)

        # Default initial condition: smooth periodic pattern in [0, 1]
        if c0 is None:
            x = np.linspace(0, self.L, N, endpoint=False)
            X, Y = np.meshgrid(x, x, indexing="ij")
            c0_arr = 0.5 * (1.0 + np.cos(X) * np.sin(Y))
        elif callable(c0):
            x = np.linspace(0, self.L, N, endpoint=False)
            X, Y = np.meshgrid(x, x, indexing="ij")
            c0_arr = c0(X, Y)
        else:
            c0_arr = np.asarray(c0, dtype=np.float64)

        c_hat = np.fft.fft2(c0_arr)
        c_save = np.empty((N, N, T))
        c_save[:, :, 0] = c0_arr

        for i in range(T - 1):
            dt_interval = t_snapshots[i + 1] - t_snapshots[i]
            if dt_interval <= 0:
                c_save[:, :, i + 1] = np.fft.ifft2(c_hat).real
                continue

            # Determine number of sub-steps from CFL
            u_i = u_snapshots[:, :, i]
            v_i = v_snapshots[:, :, i]
            u_next = u_snapshots[:, :, i + 1]
            v_next = v_snapshots[:, :, i + 1]
            U_max = max(
                float(np.sqrt(u_i**2 + v_i**2).max()),
                float(np.sqrt(u_next**2 + v_next**2).max()),
            )
            dt_cfl = 0.5 * self.dx / max(U_max, 1e-10)
            n_sub = max(int(np.ceil(dt_interval / dt_cfl)), 1)
            dt_sub = dt_interval / n_sub

            for s in range(n_sub):
                # Linearly interpolate velocity within interval
                alpha = (s + 0.5) / n_sub
                u_interp = (1.0 - alpha) * u_i + alpha * u_next
                v_interp = (1.0 - alpha) * v_i + alpha * v_next

                # RK4 sub-step
                k1 = self._rhs(c_hat, u_interp, v_interp)
                k2 = self._rhs(c_hat + 0.5 * dt_sub * k1, u_interp, v_interp)
                k3 = self._rhs(c_hat + 0.5 * dt_sub * k2, u_interp, v_interp)
                k4 = self._rhs(c_hat + dt_sub * k3, u_interp, v_interp)
                c_hat = c_hat + (dt_sub / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

            c_save[:, :, i + 1] = np.fft.ifft2(c_hat).real

        return c_save


# ======================================================================
# Rendering utilities
# ======================================================================


def field_to_rgb(
    field: np.ndarray,
    cmap_name: str = "RdBu_r",
    vmin: float | None = None,
    vmax: float | None = None,
    symmetric: bool = False,
) -> np.ndarray:
    """Convert a 2D scalar field to an RGB uint8 image via a matplotlib colormap.

    Args:
        field: (H, W) scalar array.
        cmap_name: Matplotlib colormap name.
        vmin, vmax: Color limits.  If None, derived from data.
        symmetric: Force symmetric limits around zero (useful for RdBu_r).

    Returns:
        (H, W, 3) uint8 RGB array.
    """
    cmap = matplotlib.colormaps[cmap_name]
    if symmetric:
        amax = float(np.abs(field).max()) or 1.0
        vmin, vmax = -amax, amax
    if vmin is None:
        vmin = float(field.min())
    if vmax is None:
        vmax = float(field.max())
    norm = np.clip((field - vmin) / (vmax - vmin + 1e-10), 0.0, 1.0)
    rgba = cmap(norm)  # (H, W, 4) float32
    return (rgba[:, :, :3] * 255).astype(np.uint8)


class SyntheticRenderer:
    """Renders synthetic multi-view image sequences from simulation fields.

    Camera definitions (2D placeholder):
        cam0: vorticity,          RdBu_r,   clean
        cam1: tracer,             viridis,   clean
        cam2: velocity magnitude, plasma,    Gaussian sensor noise
        cam3: vorticity,          coolwarm,  slight rotation + noise
    """

    def __init__(
        self,
        n_cameras: int = 4,
        noise_sigma: float = 5.0,
        rotation_deg: float = 3.0,
        seed: int = 42,
    ) -> None:
        """
        Args:
            n_cameras: Number of synthetic cameras.
            noise_sigma: Std of additive Gaussian noise (uint8 scale, 0-255).
            rotation_deg: Rotation angle in degrees for augmented views.
            seed: Random seed for noise generation.
        """
        self.n_cameras = n_cameras
        self.noise_sigma = noise_sigma
        self.rotation_deg = rotation_deg
        self.rng = np.random.default_rng(seed)

    def _add_noise(self, rgb: np.ndarray) -> np.ndarray:
        """Add Gaussian sensor noise to an RGB image."""
        noise = self.rng.normal(0, self.noise_sigma, size=rgb.shape)
        return np.clip(rgb.astype(np.float64) + noise, 0, 255).astype(np.uint8)

    def _rotate_image(self, rgb: np.ndarray, angle_deg: float) -> np.ndarray:
        """Rotate an RGB image by a small angle using PIL."""
        img = Image.fromarray(rgb)
        rotated = img.rotate(
            angle_deg,
            resample=Image.BILINEAR,
            expand=False,
            fillcolor=(128, 128, 128),
        )
        return np.array(rotated)

    def render_frame(
        self,
        omega: np.ndarray,
        tracer: np.ndarray | None,
        vel_mag: np.ndarray,
        cam_idx: int,
    ) -> np.ndarray:
        """Render one frame for a given camera.

        Args:
            omega: (N, N) vorticity.
            tracer: (N, N) tracer concentration, or None.
            vel_mag: (N, N) velocity magnitude.
            cam_idx: Camera index (0-3).

        Returns:
            (N, N, 3) uint8 RGB image.
        """
        if cam_idx == 0:
            # Clean vorticity
            return field_to_rgb(omega, "RdBu_r", symmetric=True)
        elif cam_idx == 1:
            # Clean tracer
            if tracer is None:
                tracer = np.zeros_like(omega)
            return field_to_rgb(tracer, "viridis")
        elif cam_idx == 2:
            # Velocity magnitude with noise
            rgb = field_to_rgb(vel_mag, "plasma")
            return self._add_noise(rgb)
        elif cam_idx == 3:
            # Vorticity, rotated, with noise
            rgb = field_to_rgb(omega, "coolwarm", symmetric=True)
            rgb = self._rotate_image(rgb, self.rotation_deg)
            return self._add_noise(rgb)
        else:
            # Extra cameras: velocity magnitude with stronger noise
            rgb = field_to_rgb(vel_mag, "inferno")
            return self._add_noise(rgb)

    def render_and_save(
        self,
        output_dir: Path,
        u: np.ndarray,
        v: np.ndarray,
        omega: np.ndarray,
        tracer: np.ndarray | None = None,
    ) -> None:
        """Render all cameras, all frames, and save as PNG.

        Args:
            output_dir: Base directory (e.g., data/synthetic/re100/).
            u: (N, N, T) x-velocity.
            v: (N, N, T) y-velocity.
            omega: (N, N, T) vorticity.
            tracer: (N, N, T) tracer, or None.
        """
        T = u.shape[2]
        output_dir = Path(output_dir)

        for cam in range(self.n_cameras):
            cam_dir = output_dir / f"cam{cam}"
            cam_dir.mkdir(parents=True, exist_ok=True)

            for t_idx in range(T):
                vel_mag = np.sqrt(u[:, :, t_idx] ** 2 + v[:, :, t_idx] ** 2)
                tracer_t = tracer[:, :, t_idx] if tracer is not None else None
                rgb = self.render_frame(omega[:, :, t_idx], tracer_t, vel_mag, cam)
                img = Image.fromarray(rgb)
                img.save(cam_dir / f"frame_{t_idx:04d}.png")


def save_ground_truth(
    output_dir: str | Path,
    solver_result: dict,
    tracer: np.ndarray | None = None,
    Re: float | None = None,
    domain_size: float = 2 * np.pi,
) -> Path:
    """Save ground-truth fields to an NPZ file using standardized keys.

    Args:
        output_dir: Directory to save into (e.g., data/synthetic/re100/).
        solver_result: Dict returned by a solver's solve() method
            (standardized format with 'velocity_components', 'coordinates', etc.).
        tracer: Passive tracer array, shape (*spatial, T), or None.
        Re: Reynolds number. If None, read from solver_result.
        domain_size: Physical domain side length.

    Returns:
        Path to the saved .npz file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "ground_truth.npz"

    vel_comps = solver_result["velocity_components"]
    coords = solver_result["coordinates"]
    spatial_dim = solver_result.get("spatial_dim", len(vel_comps))
    if Re is None:
        Re = solver_result.get("Re", 100.0)

    save_dict: dict[str, np.ndarray] = {}

    # Velocity components: velocity_0, velocity_1, [velocity_2]
    for i, vc in enumerate(vel_comps):
        save_dict[f"velocity_{i}"] = vc

    # Coordinates: coord_0, coord_1, [coord_2]
    for i, c in enumerate(coords):
        save_dict[f"coord_{i}"] = c

    # Time and metadata
    save_dict["time"] = solver_result["time"]
    save_dict["spatial_dim"] = np.int64(spatial_dim)
    save_dict["Re"] = np.float64(Re)
    save_dict["nu"] = np.float64(1.0 / Re)
    save_dict["domain_size"] = np.float64(domain_size)

    # Optional fields
    if "omega" in solver_result:
        save_dict["omega"] = solver_result["omega"]
    if tracer is not None:
        save_dict["tracer"] = tracer

    np.savez(path, **save_dict)
    return path


def load_ground_truth(path: str | Path) -> dict:
    """Load ground-truth NPZ file, handling both old and new key formats.

    Old format keys: u, v, x, y, t, omega, Re, nu, domain_size, spatial_dim
    New format keys: velocity_0, velocity_1, coord_0, coord_1, time, ...

    Returns:
        Dict with standardized keys:
            'velocity_components': list of D arrays, each (*spatial, T)
            'coordinates':         list of D 1D arrays
            'time':                1D time array
            'spatial_dim':         int
            'Re':                  float
            'nu':                  float
            'domain_size':         float
            'omega':               vorticity array (if present)
            'tracer':              tracer array (if present)
    """
    path = Path(path)
    data = dict(np.load(path, allow_pickle=False))

    if "velocity_0" in data:
        # New standardized format
        spatial_dim = int(data["spatial_dim"])
        velocity_components = [data[f"velocity_{i}"] for i in range(spatial_dim)]
        coordinates = [data[f"coord_{i}"] for i in range(spatial_dim)]
        time = data["time"]
    elif "u" in data:
        # Old format — remap
        spatial_dim = int(data.get("spatial_dim", 2))
        velocity_components = [data["u"], data["v"]]
        if spatial_dim == 3 and "w" in data:
            velocity_components.append(data["w"])
        coordinates = [data["x"], data["y"]]
        if spatial_dim == 3 and "z" in data:
            coordinates.append(data["z"])
        time = data["t"]
    else:
        raise ValueError(f"Unrecognized ground truth format in {path}")

    result: dict = {
        "velocity_components": velocity_components,
        "coordinates": coordinates,
        "time": time,
        "spatial_dim": spatial_dim,
        "Re": float(data["Re"]),
        "nu": float(data["nu"]),
        "domain_size": float(data["domain_size"]),
    }
    if "omega" in data:
        result["omega"] = data["omega"]
    if "tracer" in data:
        result["tracer"] = data["tracer"]

    return result
