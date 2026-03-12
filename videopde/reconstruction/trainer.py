"""Training loop for 4D Gaussian Splatting reconstruction.

Provides:
    ReconstructionTrainer — full training loop (skeleton, requires renderer).
    create_dummy_trajectories — generates synthetic Gaussian trajectories by
        advecting particles through a ground-truth velocity field. This is the
        primary entry point for 2D+T experiments that bypass reconstruction.
    extract_trajectories — extracts particle paths from a trained model.

The dummy trajectory generator is **fully implemented** and is critical for
testing the downstream extraction -> denoiser -> SINDy pipeline without
needing actual Gaussian Splatting reconstruction.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from videopde.config import PipelineConfig
    from videopde.reconstruction.gaussian_model import GaussianModel
    from videopde.reconstruction.renderer import Camera


# ======================================================================
# Dummy trajectory generation (fully implemented)
# ======================================================================


def _rk4_advect_step(
    positions: np.ndarray,
    u0: np.ndarray,
    v0: np.ndarray,
    u1: np.ndarray,
    v1: np.ndarray,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    dt: float,
    domain_size: float,
) -> np.ndarray:
    """Single RK4 advection step with bilinear velocity interpolation.

    Advects particles from t to t+dt using velocity linearly interpolated
    between (u0, v0) at t and (u1, v1) at t+dt. Periodic boundary conditions
    are enforced by wrapping positions modulo domain_size.

    Args:
        positions: (N, 2) current particle positions.
        u0, v0: (Nx, Ny) velocity at time t.
        u1, v1: (Nx, Ny) velocity at time t+dt.
        x_coords: (Nx,) x grid coordinates.
        y_coords: (Ny,) y grid coordinates.
        dt: Time step.
        domain_size: Physical domain side length.

    Returns:
        (N, 2) updated particle positions.
    """
    dx = x_coords[1] - x_coords[0]
    dy = y_coords[1] - y_coords[0]

    def interp_velocity(pos: np.ndarray, alpha: float) -> np.ndarray:
        """Bilinear interpolation of velocity at given positions.

        alpha=0 uses (u0,v0), alpha=1 uses (u1,v1).
        """
        u_field = (1.0 - alpha) * u0 + alpha * u1
        v_field = (1.0 - alpha) * v0 + alpha * v1

        # Wrap to periodic domain
        px = pos[:, 0] % domain_size
        py = pos[:, 1] % domain_size

        # Grid indices (fractional)
        ix = px / dx
        iy = py / dy

        Nx, Ny = u_field.shape
        ix0 = np.floor(ix).astype(int) % Nx
        iy0 = np.floor(iy).astype(int) % Ny
        ix1 = (ix0 + 1) % Nx
        iy1 = (iy0 + 1) % Ny

        fx = ix - np.floor(ix)
        fy = iy - np.floor(iy)

        # Bilinear interpolation
        def bilerp(field: np.ndarray) -> np.ndarray:
            return (
                field[ix0, iy0] * (1 - fx) * (1 - fy)
                + field[ix1, iy0] * fx * (1 - fy)
                + field[ix0, iy1] * (1 - fx) * fy
                + field[ix1, iy1] * fx * fy
            )

        return np.stack([bilerp(u_field), bilerp(v_field)], axis=-1)

    # RK4 stages
    k1 = interp_velocity(positions, 0.0)
    k2 = interp_velocity(positions + 0.5 * dt * k1, 0.5)
    k3 = interp_velocity(positions + 0.5 * dt * k2, 0.5)
    k4 = interp_velocity(positions + dt * k3, 1.0)

    new_pos = positions + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    # Wrap to periodic domain
    return new_pos % domain_size


def create_dummy_trajectories(
    u: np.ndarray,
    v: np.ndarray,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    t_array: np.ndarray,
    n_particles: int = 5000,
    noise_std: float = 0.0,
    seed: int = 42,
    domain_size: float | None = None,
) -> np.ndarray:
    """Generate synthetic Gaussian trajectories from ground-truth velocity.

    Simulates "what the reconstruction module would have produced" by seeding
    random particles in the domain and advecting them forward through the
    ground-truth velocity field using RK4 integration with bilinear
    interpolation.

    This is the primary mechanism for testing the full extraction -> denoiser ->
    SINDy pipeline without needing actual Gaussian Splatting reconstruction.

    The returned trajectories have the same format as extract_trajectories(),
    so downstream code is agnostic to the source.

    Args:
        u: (Nx, Ny, T) x-velocity field at snapshot times.
        v: (Nx, Ny, T) y-velocity field at snapshot times.
        x_coords: (Nx,) x grid coordinates.
        y_coords: (Ny,) y grid coordinates.
        t_array: (T,) snapshot times.
        n_particles: Number of particles to seed.
        noise_std: Standard deviation of Gaussian noise added to positions
            at each timestep (in physical units). 0.0 = clean trajectories.
        seed: Random seed for reproducible particle seeding and noise.
        domain_size: Physical domain side length. If None, inferred from
            x_coords as x_coords[-1] + dx.

    Returns:
        (n_particles, T, 2) array of particle positions at each snapshot time.

    Example:
        >>> from videopde.utils.data_loader import SyntheticDataset
        >>> ds = SyntheticDataset("data/synthetic/re100")
        >>> u, v = ds.get_velocity_field()
        >>> x, y = ds.get_grid()
        >>> t = ds.get_time()
        >>> traj = create_dummy_trajectories(u, v, x, y, t, n_particles=1000)
        >>> print(traj.shape)  # (1000, T, 2)
    """
    rng = np.random.default_rng(seed)
    T = len(t_array)
    Nx, Ny = u.shape[0], u.shape[1]

    if domain_size is None:
        dx = x_coords[1] - x_coords[0]
        domain_size = float(x_coords[-1] + dx)

    # Seed particles uniformly in [0, domain_size)^2
    positions = rng.uniform(0, domain_size, size=(n_particles, 2))

    trajectories = np.empty((n_particles, T, 2))
    trajectories[:, 0, :] = positions

    # Advect through each snapshot interval
    for i in range(T - 1):
        dt = t_array[i + 1] - t_array[i]
        if dt <= 0:
            trajectories[:, i + 1, :] = positions
            continue

        # Sub-step if needed (adaptive based on CFL-like criterion)
        vel_max = max(
            np.sqrt(u[:, :, i] ** 2 + v[:, :, i] ** 2).max(),
            np.sqrt(u[:, :, i + 1] ** 2 + v[:, :, i + 1] ** 2).max(),
        )
        dx_grid = x_coords[1] - x_coords[0]
        dt_cfl = 0.5 * dx_grid / max(vel_max, 1e-10)
        n_sub = max(int(np.ceil(dt / dt_cfl)), 1)
        dt_sub = dt / n_sub

        for _ in range(n_sub):
            positions = _rk4_advect_step(
                positions,
                u[:, :, i],
                v[:, :, i],
                u[:, :, i + 1],
                v[:, :, i + 1],
                x_coords,
                y_coords,
                dt_sub,
                domain_size,
            )

        # Add observation noise
        if noise_std > 0:
            positions = positions + rng.normal(0, noise_std, size=positions.shape)
            positions = positions % domain_size

        trajectories[:, i + 1, :] = positions

    return trajectories


# ======================================================================
# Trajectory extraction from trained model
# ======================================================================


def extract_trajectories(
    model: GaussianModel,
    deformation_mlp: torch.nn.Module,
    t_array: np.ndarray,
    device: str = "cpu",
) -> np.ndarray:
    """Extract Gaussian center trajectories from a trained model.

    Queries the deformation network at each snapshot time to get the
    deformed positions of all Gaussians, producing a (N, T, D) trajectory
    array identical in format to create_dummy_trajectories().

    Args:
        model: Trained GaussianModel.
        deformation_mlp: Trained DeformationMLP.
        t_array: (T,) snapshot times (will be normalized to [0, 1]).
        device: Torch device for inference.

    Returns:
        (N, T, D) numpy array of Gaussian center positions over time.
    """
    model.eval()
    deformation_mlp.eval()

    T = len(t_array)
    t_min, t_max = t_array.min(), t_array.max()
    t_range = t_max - t_min if t_max > t_min else 1.0

    with torch.no_grad():
        canonical_pos = model.means.to(device)  # (N, D)
        N, D = canonical_pos.shape
        trajectories = np.empty((N, T, D))

        for i, t_val in enumerate(t_array):
            t_norm = (t_val - t_min) / t_range
            t_tensor = torch.tensor([t_norm], dtype=torch.float32, device=device)
            deltas = deformation_mlp(canonical_pos, t_tensor)
            deformed_pos = canonical_pos + deltas["delta_means"]
            trajectories[:, i, :] = deformed_pos.cpu().numpy()

    return trajectories


# ======================================================================
# Training loop (skeleton)
# ======================================================================


class ReconstructionTrainer:
    """Trainer for Stage 1: 4D Gaussian Splatting.

    Handles the full optimization loop: forward rendering, loss computation,
    backpropagation, adaptive density control, learning rate scheduling,
    and checkpointing.

    This is a skeleton — the training loop requires a functional renderer
    (CUDA rasterizer) which is not available in the 2D+T configuration.
    For 2D+T experiments, use create_dummy_trajectories() instead.

    Training procedure (for reference / future implementation):
        for iteration in range(num_iterations):
            1. Sample random (time_idx, view_idx) pair
            2. Normalize time to [0, 1]: t = time_idx / (T - 1)
            3. Get deformation deltas: deltas = deformation_mlp(model.means, t)
            4. Get deformed Gaussians: gaussians = model(deltas)
            5. Render: rendered = renderer(gaussians, cameras[view_idx])
            6. Compute losses:
                L_photo = w_l1 * L1(rendered, gt) + w_ssim * SSIM(rendered, gt)
                L_reg = w_temporal * Temporal + w_opacity * Opacity + w_scale * Scale
                L = L_photo + L_reg
            7. Backward + optimizer step (separate param groups with different LRs)
            8. Every densify_interval iterations: model.densify_and_prune()
            9. Update learning rate schedule
           10. Log to wandb (optional) + periodic checkpoint
    """

    def __init__(
        self,
        config: PipelineConfig,
        model: GaussianModel,
        cameras: list[Camera],
        images: torch.Tensor,
    ) -> None:
        """
        Args:
            config: Full pipeline configuration.
            model: GaussianModel to optimize.
            cameras: List of Camera objects for each view.
            images: (T, V, H, W, 3) ground-truth image tensor
                (T=timesteps, V=views).
        """
        self.config = config
        self.model = model
        self.cameras = cameras
        self.images = images

        # Optimizer and scheduler would be configured here with per-parameter-
        # group learning rates:
        #   means:              lr * 1.0
        #   log_scales:         lr * 1.0
        #   quaternions:        lr * 1.0
        #   opacity_logits:     lr * 0.05
        #   sh_coeffs:          lr / 20
        #   deformation_mlp:    lr * 0.1
        #
        # Scheduler: exponential decay from lr to lr * 0.01 over num_iterations

    def train(self) -> dict[str, list[float]]:
        """Run the full reconstruction training loop.

        Returns:
            Dict of loss curves: {'total': [...], 'photo': [...], 'reg': [...]}.

        Raises:
            NotImplementedError: Requires functional renderer.
        """
        raise NotImplementedError(
            "Full reconstruction training requires a CUDA renderer. "
            "For 2D+T experiments, use create_dummy_trajectories() to "
            "generate particle paths from ground-truth velocity fields."
        )

    def save_checkpoint(self, path: Path) -> None:
        """Save model, deformation network, and optimizer state.

        Args:
            path: Output .pt checkpoint file.
        """
        raise NotImplementedError

    def load_checkpoint(self, path: Path) -> int:
        """Restore from checkpoint.

        Args:
            path: Checkpoint .pt file.

        Returns:
            Iteration number at the time of saving.
        """
        raise NotImplementedError
