"""Training loop for the physics-informed velocity denoiser.

Trains the U-Net to denoise velocity fields extracted from Gaussian
reconstructions, using a combination of reconstruction and physics losses.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from videopde.config import PipelineConfig
    from videopde.denoiser.unet import PhysicsUNet


class DenoiserTrainer:
    """Trainer for Stage 2b: Physics-informed denoising.

    Trains on pairs of (noisy_velocity, noisy_velocity) with physics
    regularization — this is self-supervised (no clean ground truth needed).
    Optionally, if ground-truth velocity is available (synthetic data),
    can add a supervised term.
    """

    def __init__(
        self,
        config: PipelineConfig,
        model: PhysicsUNet,
        velocity_fields: torch.Tensor,
    ) -> None:
        """
        Args:
            config: Full pipeline configuration.
            model: The U-Net denoiser model.
            velocity_fields: (T, *grid_resolution, D) extracted velocity fields.
        """
        self.config = config
        self.model = model
        self.velocity_fields = velocity_fields

        # TODO: Set up optimizer (Adam, config.denoiser.learning_rate)
        # TODO: Set up LR scheduler (CosineAnnealingLR over num_epochs)
        # TODO: Compute grid spacing dx from domain_size / grid_resolution
        # TODO: Reshape velocity_fields for batched training:
        #       (T, *grid_res, D) -> (T, D, *grid_res) for conv input

    def train(self) -> dict[str, list[float]]:
        """Run the denoiser training loop.

        Returns:
            Dict of loss curves per component.
        """
        # TODO: Implement training loop:
        #   for epoch in range(num_epochs):
        #       for t in range(T):  (or DataLoader over time frames)
        #           v_noisy = velocity_fields[t]  # (1, D, *grid_res)
        #           v_denoised = model(v_noisy)
        #           loss_dict = combined_denoiser_loss(
        #               v_denoised, v_noisy, dx,
        #               denoised_prev=prev_denoised,
        #               dt=config.data.dt,
        #               **denoiser_loss_weights
        #           )
        #           loss_dict['total'].backward()
        #           optimizer.step()
        #       scheduler.step()
        #       Log epoch metrics
        raise NotImplementedError

    def denoise_all(self) -> torch.Tensor:
        """Apply trained denoiser to all velocity fields.

        Returns:
            (T, *grid_resolution, D) denoised velocity fields.
        """
        # TODO: Run model in eval mode on all time frames, return stacked result
        raise NotImplementedError

    def save_checkpoint(self, path: Path) -> None:
        """Save denoiser model and optimizer state."""
        # TODO: torch.save(...)
        raise NotImplementedError

    def load_checkpoint(self, path: Path) -> None:
        """Load denoiser model and optimizer state."""
        # TODO: Load and restore state dicts
        raise NotImplementedError
