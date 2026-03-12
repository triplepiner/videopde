"""Training loop for the physics-informed velocity denoiser.

Manages model creation, training data generation (noise augmentation),
training loop with Adam + ReduceLROnPlateau, and numpy inference.

NOTE on 3D+T: The current architecture uses Conv3d which handles 2D+T
perfectly (x, y, t as three spatial-like dimensions). For 3D+T, the
input would be (B, 3, Nx, Ny, Nz, T) — a 4D volume. Since PyTorch
has no Conv4d, extending to 3D+T will require architectural changes
(e.g., factored 3D+1D convolutions, treating time as batch, etc.).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from videopde.denoiser.losses import PhysicsAwareLoss
from videopde.denoiser.unet import PhysicsDenoiserUNet, SimpleConvDenoiser

if TYPE_CHECKING:
    from videopde.config import PipelineConfig


class DenoiserTrainer:
    """Trainer for Stage 2b: Physics-informed denoising.

    During training, clean velocity fields are corrupted with Gaussian
    noise at multiple levels. The reconstruction loss is supervised
    (compares to clean GT), while physics losses (divergence, temporal
    TV, spatial smoothness) are self-supervised (depend only on output).

    Args:
        config: Full pipeline configuration.
        model_type: 'unet' for PhysicsDenoiserUNet, 'simple' for
            SimpleConvDenoiser baseline.
        device: Compute device. If None, uses config.device.
    """

    def __init__(
        self,
        config: PipelineConfig,
        model_type: str = "unet",
        device: str | None = None,
    ) -> None:
        self.config = config
        self.device = torch.device(device or config.device)

        spatial_dim = config.data.spatial_dim
        dc = config.denoiser

        # Create model
        if model_type == "unet":
            self.model = PhysicsDenoiserUNet(
                in_channels=spatial_dim,
                base_channels=dc.base_channels,
                num_levels=dc.num_levels,
            ).to(self.device)
        else:
            self.model = SimpleConvDenoiser(
                in_channels=spatial_dim,
            ).to(self.device)

        # Grid spacings from domain geometry
        grid_res = config.extraction.grid_resolution
        domain = config.data.domain_size
        spacings = tuple(d / n for d, n in zip(domain, grid_res))

        # Loss function
        self.loss_fn = PhysicsAwareLoss(
            spatial_spacings=spacings,
            dt=config.data.dt,
            lambda_recon=dc.lambda_recon,
            lambda_div=dc.lambda_div,
            lambda_temp=dc.lambda_temporal,
            lambda_smooth=dc.lambda_smooth,
        )

        # Optimizer and scheduler
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=dc.learning_rate
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", patience=50, factor=0.5
        )

    # ------------------------------------------------------------------
    # Dimension reshuffling helpers
    # ------------------------------------------------------------------

    def _numpy_to_tensor(self, velocity: np.ndarray) -> torch.Tensor:
        """Convert numpy velocity to model input tensor.

        Args:
            velocity: (*spatial, T, D) numpy array.

        Returns:
            (1, D, *spatial, T) float32 tensor on self.device.
        """
        # Move D (last) to front, keeping spatial and T order
        # (*spatial, T, D) → (D, *spatial, T)
        tensor = np.moveaxis(velocity, -1, 0)
        return (
            torch.from_numpy(tensor.copy())
            .float()
            .unsqueeze(0)
            .to(self.device)
        )

    def _tensor_to_numpy(self, tensor: torch.Tensor) -> np.ndarray:
        """Convert model output tensor to numpy velocity.

        Args:
            tensor: (1, D, *spatial, T) tensor.

        Returns:
            (*spatial, T, D) numpy array.
        """
        # (1, D, *spatial, T) → (D, *spatial, T) → (*spatial, T, D)
        arr = tensor.squeeze(0).detach().cpu().numpy()
        return np.moveaxis(arr, 0, -1)

    # ------------------------------------------------------------------
    # Training data generation
    # ------------------------------------------------------------------

    def prepare_training_data(
        self,
        clean_velocity: np.ndarray,
        noise_levels: tuple[float, ...] | None = None,
        seed: int = 42,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Create (noisy, clean) training pairs from clean velocity data.

        Each noise level produces one sample in the batch, with fresh
        Gaussian noise scaled by noise_level * std(clean_velocity).

        Args:
            clean_velocity: (*spatial, T, D) clean velocity field.
            noise_levels: Noise fractions. Defaults to config.denoiser.noise_levels.
            seed: Random seed for reproducibility.

        Returns:
            (noisy, clean) tensors, each (B, D, *spatial, T) where
            B = len(noise_levels).
        """
        if noise_levels is None:
            noise_levels = self.config.denoiser.noise_levels

        rng = np.random.default_rng(seed)

        # (*spatial, T, D) → (D, *spatial, T)
        clean_perm = np.moveaxis(clean_velocity, -1, 0)
        std = float(np.std(clean_velocity))

        B = len(noise_levels)
        clean_batch = np.stack([clean_perm] * B, axis=0)  # (B, D, *spatial, T)
        noisy_batch = clean_batch.copy()

        for i, level in enumerate(noise_levels):
            noise = rng.normal(0.0, level * std, size=clean_perm.shape)
            noisy_batch[i] = clean_perm + noise

        return (
            torch.from_numpy(noisy_batch).float().to(self.device),
            torch.from_numpy(clean_batch).float().to(self.device),
        )

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(
        self,
        clean_velocity: np.ndarray,
        noise_levels: tuple[float, ...] | None = None,
        seed: int = 42,
    ) -> dict[str, list[float]]:
        """Train the denoiser on clean velocity data with noise augmentation.

        Each epoch, fresh noise is sampled at each noise level to prevent
        overfitting to a fixed noise realization.

        Args:
            clean_velocity: (*spatial, T, D) clean velocity field (numpy).
            noise_levels: Noise fractions. Defaults to config.denoiser.noise_levels.
            seed: Base random seed (incremented each epoch for fresh noise).

        Returns:
            Dict of loss curves: keys are 'total', 'recon', 'div',
            'temporal', 'smooth', each mapping to a list of per-epoch values.
        """
        if noise_levels is None:
            noise_levels = self.config.denoiser.noise_levels

        num_epochs = self.config.denoiser.num_epochs
        self.model.train()
        history: dict[str, list[float]] = defaultdict(list)

        for epoch in range(num_epochs):
            # Fresh noise each epoch
            noisy, clean = self.prepare_training_data(
                clean_velocity, noise_levels, seed=seed + epoch
            )

            self.optimizer.zero_grad()
            denoised = self.model(noisy)
            total, components = self.loss_fn(denoised, clean, return_components=True)
            total.backward()
            self.optimizer.step()
            # Monitor recon loss for scheduler, not total — physics loss
            # floors (clean fields have nonzero div/Laplacian numerically)
            # would otherwise trigger premature LR decay.
            self.scheduler.step(components["recon"])

            for key, val in components.items():
                history[key].append(val)

            # Optional wandb logging
            if self.config.use_wandb:
                try:
                    import wandb

                    wandb.log(
                        {f"denoiser/{k}": v for k, v in components.items()},
                        step=epoch,
                    )
                except ImportError:
                    pass

        return dict(history)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def denoise(self, velocity_field: np.ndarray) -> np.ndarray:
        """Denoise a velocity field.

        Handles the numpy ↔ tensor dimension reshuffling:
        numpy stores channels last (*spatial, T, D), PyTorch expects
        channels first (B, D, *spatial, T).

        Args:
            velocity_field: (*spatial, T, D) numpy array.

        Returns:
            (*spatial, T, D) denoised numpy array.
        """
        self.model.eval()
        tensor = self._numpy_to_tensor(velocity_field)  # (1, D, *spatial, T)
        with torch.no_grad():
            denoised = self.model(tensor)
        return self._tensor_to_numpy(denoised)

    # ------------------------------------------------------------------
    # Checkpoints
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: str | Path) -> None:
        """Save model, optimizer, and scheduler state."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
            },
            path,
        )

    def load_checkpoint(self, path: str | Path) -> None:
        """Load model, optimizer, and scheduler state."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler"])
