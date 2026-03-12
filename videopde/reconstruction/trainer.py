"""Training loop for 4D Gaussian Splatting reconstruction.

Optimizes the Gaussian model + deformation network to reconstruct
multi-view video sequences. Includes adaptive density control
(densification/pruning) on a schedule.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from videopde.config import PipelineConfig
    from videopde.reconstruction.gaussian_model import GaussianModel
    from videopde.reconstruction.renderer import Camera


class ReconstructionTrainer:
    """Trainer for Stage 1: 4D Gaussian Splatting.

    Handles the optimization loop, learning rate scheduling,
    adaptive density control, and checkpointing.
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
            model: The Gaussian model to optimize.
            cameras: List of Camera objects for each view.
            images: (T, V, H, W, 3) ground-truth image tensor
                    (T=time steps, V=views).
        """
        self.config = config
        self.model = model
        self.cameras = cameras
        self.images = images

        # TODO: Set up optimizers with per-parameter-group learning rates:
        #   - means: lr * 1.0
        #   - scales: lr * 1.0
        #   - rotations: lr * 1.0
        #   - opacities: lr * 0.05
        #   - sh_coeffs: lr * (1/20)
        #   - deformation_network: lr * 0.1
        #
        # TODO: Set up learning rate scheduler:
        #   - Exponential decay from lr to lr * 0.01 over num_iterations

    def train(self) -> dict[str, list[float]]:
        """Run the full reconstruction training loop.

        Returns:
            Dict of loss curves: {'total': [...], 'photo': [...], 'reg': [...]}.
        """
        # TODO: Implement training loop:
        #   for iteration in range(num_iterations):
        #       1. Sample random (time_idx, view_idx) pair
        #       2. Get deformed Gaussians at time t: gaussians = model(t)
        #       3. Render: rendered = renderer(gaussians, cameras[view_idx])
        #       4. Compute losses: L = lambda_photo * L_photo + lambda_reg * L_reg
        #       5. Backward + optimizer step
        #       6. Every densify_interval: model.densify_and_prune()
        #       7. Log metrics (optionally to wandb)
        #       8. Checkpoint periodically
        raise NotImplementedError

    def save_checkpoint(self, path: Path) -> None:
        """Save model and optimizer state.

        Args:
            path: Output checkpoint file path.
        """
        # TODO: torch.save({'model': ..., 'optimizer': ..., 'iteration': ...}, path)
        raise NotImplementedError

    def load_checkpoint(self, path: Path) -> int:
        """Load model and optimizer state from checkpoint.

        Args:
            path: Checkpoint file path.

        Returns:
            The iteration number at which training was saved.
        """
        # TODO: Load and restore state dicts
        raise NotImplementedError
