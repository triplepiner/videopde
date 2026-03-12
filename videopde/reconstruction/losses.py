"""Loss functions for 4D Gaussian Splatting reconstruction.

All losses are fully implemented and dimension-agnostic (work on any spatial
resolution). They operate on image tensors in (B, C, H, W) or (H, W, C) format.

Includes:
    - L1 photometric loss
    - SSIM loss (implemented from scratch using conv2d with Gaussian window)
    - Depth ranking loss (negative Pearson correlation)
    - Temporal smoothness loss (L2 on deformation deltas between timesteps)
    - Opacity regularization (binary cross-entropy toward 0/1)
    - Combined weighted loss
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


# ======================================================================
# Photometric losses
# ======================================================================


def l1_loss(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-pixel L1 photometric loss.

    Args:
        predicted: (...) predicted values (any shape, must match target).
        target: (...) ground-truth values.

    Returns:
        Scalar mean absolute error.
    """
    return torch.abs(predicted - target).mean()


def _gaussian_window(size: int, sigma: float, channels: int) -> torch.Tensor:
    """Create a 2D Gaussian window for SSIM computation.

    Args:
        size: Window size (should be odd).
        sigma: Standard deviation of the Gaussian.
        channels: Number of channels (for depthwise convolution).

    Returns:
        (channels, 1, size, size) normalized Gaussian kernel.
    """
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    g = g / g.sum()

    # Outer product -> 2D kernel
    window_2d = g.unsqueeze(1) @ g.unsqueeze(0)  # (size, size)
    window_2d = window_2d / window_2d.sum()

    # Expand for depthwise conv: (channels, 1, size, size)
    return window_2d.unsqueeze(0).unsqueeze(0).expand(channels, 1, size, size).contiguous()


def ssim_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    size_average: bool = True,
) -> torch.Tensor:
    """Structural Similarity Index (SSIM) loss: 1 - SSIM.

    Implements SSIM from scratch using depthwise conv2d with a Gaussian
    window, following Wang et al. 2004. No external dependencies.

    Expects inputs in (B, C, H, W) format. If inputs are (H, W, C), they
    are automatically transposed.

    SSIM(x, y) = (2 mu_x mu_y + C1)(2 sigma_xy + C2) /
                 ((mu_x^2 + mu_y^2 + C1)(sigma_x^2 + sigma_y^2 + C2))

    where C1 = (0.01 * L)^2, C2 = (0.03 * L)^2, L = dynamic range.

    Args:
        predicted: Predicted image, (B, C, H, W) or (H, W, C).
        target: Ground-truth image, same shape as predicted.
        window_size: Size of the Gaussian smoothing window.
        sigma: Std of the Gaussian window.
        size_average: If True, return mean SSIM; else per-pixel.

    Returns:
        Scalar loss = 1 - mean(SSIM).
    """
    # Handle (H, W, C) input
    if predicted.dim() == 3:
        predicted = predicted.permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)
        target = target.permute(2, 0, 1).unsqueeze(0)

    C = predicted.shape[1]
    window = _gaussian_window(window_size, sigma, C).to(
        device=predicted.device, dtype=predicted.dtype
    )
    pad = window_size // 2

    # Depthwise convolution for local statistics
    mu_x = F.conv2d(predicted, window, padding=pad, groups=C)
    mu_y = F.conv2d(target, window, padding=pad, groups=C)

    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = F.conv2d(predicted * predicted, window, padding=pad, groups=C) - mu_x_sq
    sigma_y_sq = F.conv2d(target * target, window, padding=pad, groups=C) - mu_y_sq
    sigma_xy = F.conv2d(predicted * target, window, padding=pad, groups=C) - mu_xy

    # SSIM constants (assuming dynamic range L = 1.0)
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / (
        (mu_x_sq + mu_y_sq + C1) * (sigma_x_sq + sigma_y_sq + C2)
    )

    if size_average:
        return 1.0 - ssim_map.mean()
    return 1.0 - ssim_map


# ======================================================================
# Depth loss
# ======================================================================


def depth_loss(
    predicted_depth: torch.Tensor,
    target_depth: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Depth ranking loss via negative Pearson correlation.

    Pearson correlation is scale-and-shift invariant, making it suitable for
    comparing rendered depth against monocular depth estimates (which have
    unknown scale/shift).

    L = 1 - corr(predicted, target)  in [0, 2]

    Args:
        predicted_depth: (H, W) or (B, 1, H, W) predicted depth.
        target_depth: Same shape, reference depth.
        mask: Optional (H, W) or (B, 1, H, W) binary mask for valid pixels.

    Returns:
        Scalar depth loss.
    """
    pred = predicted_depth.flatten()
    tgt = target_depth.flatten()

    if mask is not None:
        m = mask.flatten().bool()
        pred = pred[m]
        tgt = tgt[m]

    if pred.numel() < 2:
        return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

    pred_centered = pred - pred.mean()
    tgt_centered = tgt - tgt.mean()

    numerator = (pred_centered * tgt_centered).sum()
    denominator = torch.sqrt(
        (pred_centered ** 2).sum() * (tgt_centered ** 2).sum()
    ).clamp(min=1e-8)

    correlation = numerator / denominator
    return 1.0 - correlation


# ======================================================================
# Regularization losses
# ======================================================================


def temporal_smoothness_loss(
    deltas_t0: dict[str, torch.Tensor],
    deltas_t1: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Temporal smoothness: penalize large changes in deformation between timesteps.

    L = mean(||delta_means_t1 - delta_means_t0||^2)
      + mean(||delta_scales_t1 - delta_scales_t0||^2)
      + mean(||delta_rotations_t1 - delta_rotations_t0||^2)

    Encourages the deformation field to vary smoothly in time, preventing
    jittery frame-to-frame motion.

    Args:
        deltas_t0: Deformation deltas at time t.
        deltas_t1: Deformation deltas at time t + dt.

    Returns:
        Scalar smoothness loss.
    """
    loss = torch.tensor(0.0, device=next(iter(deltas_t0.values())).device)

    for key in ["delta_means", "delta_scales", "delta_rotations"]:
        if key in deltas_t0 and key in deltas_t1:
            diff = deltas_t1[key] - deltas_t0[key]
            loss = loss + (diff ** 2).mean()

    return loss


def opacity_regularization(opacities: torch.Tensor) -> torch.Tensor:
    """Entropy-based opacity regularization encouraging binary (0 or 1) values.

    L = -mean(o * log(o + eps) + (1 - o) * log(1 - o + eps))

    Minimizing this encourages each Gaussian to be either fully opaque or
    fully transparent, reducing visual artifacts from semi-transparent
    "floaters."

    Args:
        opacities: (N,) or (N, 1) opacity values in (0, 1).

    Returns:
        Scalar regularization loss.
    """
    o = opacities.clamp(1e-6, 1.0 - 1e-6)
    entropy = -(o * torch.log(o) + (1.0 - o) * torch.log(1.0 - o))
    return entropy.mean()


def scale_regularization(
    scales: torch.Tensor,
    threshold: float = 0.1,
) -> torch.Tensor:
    """Penalize excessively large Gaussians.

    L = mean(max(0, log(scale) - log(threshold))^2)

    Prevents individual Gaussians from growing to cover the entire scene,
    which would degrade reconstruction quality.

    Args:
        scales: (N, D) activated (positive) scale values.
        threshold: Scale above which the penalty activates.

    Returns:
        Scalar regularization loss.
    """
    log_excess = torch.clamp(torch.log(scales) - math.log(threshold), min=0.0)
    return (log_excess ** 2).mean()


# ======================================================================
# Combined loss
# ======================================================================


class ReconstructionLoss(torch.nn.Module):
    """Weighted combination of all reconstruction losses.

    Total = w_l1 * L1 + w_ssim * SSIM + w_depth * Depth
          + w_temporal * Temporal + w_opacity * Opacity + w_scale * Scale

    Any weight set to 0.0 disables that term entirely (no computation).
    """

    def __init__(
        self,
        w_l1: float = 0.8,
        w_ssim: float = 0.2,
        w_depth: float = 0.0,
        w_temporal: float = 0.01,
        w_opacity: float = 0.001,
        w_scale: float = 0.001,
    ) -> None:
        super().__init__()
        self.w_l1 = w_l1
        self.w_ssim = w_ssim
        self.w_depth = w_depth
        self.w_temporal = w_temporal
        self.w_opacity = w_opacity
        self.w_scale = w_scale

    def forward(
        self,
        predicted_rgb: torch.Tensor,
        target_rgb: torch.Tensor,
        opacities: torch.Tensor | None = None,
        scales: torch.Tensor | None = None,
        predicted_depth: torch.Tensor | None = None,
        target_depth: torch.Tensor | None = None,
        deltas_t0: dict[str, torch.Tensor] | None = None,
        deltas_t1: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute all active loss terms.

        Args:
            predicted_rgb: Rendered image.
            target_rgb: Ground-truth image.
            opacities: (N,) Gaussian opacities (for regularization).
            scales: (N, D) Gaussian scales (for regularization).
            predicted_depth: Rendered depth map (optional).
            target_depth: Reference depth map (optional).
            deltas_t0: Deformation at time t (optional).
            deltas_t1: Deformation at time t+dt (optional).

        Returns:
            Dict with 'total' and individual loss terms as scalars.
        """
        device = predicted_rgb.device
        losses: dict[str, torch.Tensor] = {}
        total = torch.tensor(0.0, device=device)

        if self.w_l1 > 0:
            losses["l1"] = l1_loss(predicted_rgb, target_rgb)
            total = total + self.w_l1 * losses["l1"]

        if self.w_ssim > 0:
            losses["ssim"] = ssim_loss(predicted_rgb, target_rgb)
            total = total + self.w_ssim * losses["ssim"]

        if self.w_depth > 0 and predicted_depth is not None and target_depth is not None:
            losses["depth"] = depth_loss(predicted_depth, target_depth)
            total = total + self.w_depth * losses["depth"]

        if self.w_temporal > 0 and deltas_t0 is not None and deltas_t1 is not None:
            losses["temporal"] = temporal_smoothness_loss(deltas_t0, deltas_t1)
            total = total + self.w_temporal * losses["temporal"]

        if self.w_opacity > 0 and opacities is not None:
            losses["opacity_reg"] = opacity_regularization(opacities)
            total = total + self.w_opacity * losses["opacity_reg"]

        if self.w_scale > 0 and scales is not None:
            losses["scale_reg"] = scale_regularization(scales)
            total = total + self.w_scale * losses["scale_reg"]

        losses["total"] = total
        return losses
