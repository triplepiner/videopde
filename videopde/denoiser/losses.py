"""Physics-aware loss for velocity field denoising.

Combines supervised reconstruction with self-supervised physics constraints:
    L = λ_recon · MSE(denoised, clean)
      + λ_div  · ‖∇·u*‖²          (incompressibility)
      + λ_temp · TV_t(u*)           (temporal smoothness)
      + λ_smooth · ‖∇²u*‖²         (spatial smoothness)

During training, reconstruction_loss is supervised (requires clean GT).
The physics terms (divergence, temporal TV, spatial smoothness) are
self-supervised — they depend only on the denoised output. This means
at inference on real data (no GT), the physics constraints still
regularize via fine-tuning or test-time optimization.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

from videopde.utils.derivatives import TorchFiniteDifferenceOperators


class PhysicsAwareLoss:
    """Combined physics-aware loss for denoiser training.

    Uses TorchFiniteDifferenceOperators for all spatial derivative
    computations, ensuring full differentiability through autograd.

    Args:
        spatial_spacings: Grid spacing per spatial dimension, e.g. (dx, dy).
        dt: Time step between consecutive frames.
        lambda_recon: Weight for reconstruction (MSE) loss.
        lambda_div: Weight for divergence penalty.
        lambda_temp: Weight for temporal total-variation loss.
        lambda_smooth: Weight for spatial smoothness (Laplacian) loss.
    """

    def __init__(
        self,
        spatial_spacings: Sequence[float],
        dt: float,
        lambda_recon: float = 1.0,
        lambda_div: float = 0.1,
        lambda_temp: float = 0.05,
        lambda_smooth: float = 0.01,
    ) -> None:
        self.spatial_ops = TorchFiniteDifferenceOperators(*spatial_spacings)
        self.dt = dt
        self.lambda_recon = lambda_recon
        self.lambda_div = lambda_div
        self.lambda_temp = lambda_temp
        self.lambda_smooth = lambda_smooth

    def _to_spatial_first(
        self, velocity: torch.Tensor
    ) -> list[torch.Tensor]:
        """Extract per-component tensors with spatial dims first.

        Args:
            velocity: (B, D, *spatial, T) tensor.

        Returns:
            List of D tensors each of shape (*spatial, T, B), which
            puts the spatial dims first so TorchFiniteDifferenceOperators
            axes 0..ndim-1 map to the correct spatial dimensions.
        """
        D = velocity.shape[1]
        components = []
        for d in range(D):
            comp = velocity[:, d]  # (B, *spatial, T)
            # Move batch dim to end: (*spatial, T, B)
            comp = comp.permute(*range(1, comp.ndim), 0)
            components.append(comp)
        return components

    def reconstruction_loss(
        self, denoised: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """MSE between denoised output and clean target.

        Args:
            denoised: (B, D, *spatial, T) denoised velocity.
            target: (B, D, *spatial, T) clean ground-truth velocity.

        Returns:
            Scalar MSE loss.
        """
        return F.mse_loss(denoised, target)

    def divergence_loss(self, velocity: torch.Tensor) -> torch.Tensor:
        """Incompressibility penalty: mean(‖∇·u‖²).

        This is the KEY physics constraint — for incompressible flows
        the velocity field must be divergence-free (∇·u = 0).

        Args:
            velocity: (B, D, *spatial, T) denoised velocity field.

        Returns:
            Scalar divergence penalty.
        """
        comps = self._to_spatial_first(velocity)
        div = self.spatial_ops.divergence(*comps)  # (*spatial, T, B)
        return (div**2).mean()

    def temporal_tv_loss(self, velocity: torch.Tensor) -> torch.Tensor:
        """Temporal total variation: mean(|u(t+1) - u(t)|).

        Suppresses temporal noise while allowing real dynamics (L1 penalty
        is less aggressive than L2 on large real changes).

        Args:
            velocity: (B, D, *spatial, T) denoised velocity field.

        Returns:
            Scalar temporal TV loss.
        """
        # Time is the last dimension
        diff = velocity[..., 1:] - velocity[..., :-1]
        return diff.abs().mean()

    def spatial_smoothness_loss(self, velocity: torch.Tensor) -> torch.Tensor:
        """Spatial smoothness via Laplacian penalty: mean(‖∇²u‖²).

        Penalizes high-frequency spatial noise.

        Args:
            velocity: (B, D, *spatial, T) denoised velocity field.

        Returns:
            Scalar smoothness loss.
        """
        comps = self._to_spatial_first(velocity)
        total = torch.tensor(0.0, device=velocity.device, dtype=velocity.dtype)
        for comp in comps:
            lap = self.spatial_ops.laplacian(comp)  # (*spatial, T, B)
            total = total + (lap**2).mean()
        return total

    def __call__(
        self,
        denoised: torch.Tensor,
        target: torch.Tensor,
        return_components: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        """Compute total weighted loss.

        Args:
            denoised: (B, D, *spatial, T) denoised velocity.
            target: (B, D, *spatial, T) clean target velocity.
            return_components: If True, also return a dict of per-component
                loss values (detached floats) for logging.

        Returns:
            total_loss (scalar tensor), or (total_loss, component_dict).
        """
        l_recon = self.reconstruction_loss(denoised, target)
        l_div = self.divergence_loss(denoised)
        l_temp = self.temporal_tv_loss(denoised)
        l_smooth = self.spatial_smoothness_loss(denoised)

        total = (
            self.lambda_recon * l_recon
            + self.lambda_div * l_div
            + self.lambda_temp * l_temp
            + self.lambda_smooth * l_smooth
        )

        if return_components:
            components = {
                "total": total.item(),
                "recon": l_recon.item(),
                "div": l_div.item(),
                "temporal": l_temp.item(),
                "smooth": l_smooth.item(),
            }
            return total, components
        return total
