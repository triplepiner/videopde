"""Differentiable Gaussian splatting renderer.

Full rendering pipeline:
    1. Transform 3D Gaussians to camera frame
    2. Project onto image plane (perspective or orthographic)
    3. Compute 2D screen-space covariance via the EWA splatting Jacobian
    4. Sort by depth (front-to-back)
    5. Tile-based rasterization with per-pixel alpha compositing

This module is a **skeleton** — the actual differentiable rasterization requires
a CUDA backend (e.g. gsplat, diff-gaussian-rasterization). For the 2D+T
experiments in this project, reconstruction is bypassed entirely: ground-truth
or noisy velocity fields are used directly through the extraction module.

The Camera dataclass and projection math are implemented since they're useful
for visualization and for the future 3D+ScalarFlow experiments.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn


@dataclass
class Camera:
    """Pinhole camera model with intrinsics and extrinsics.

    Supports both 2D and 3D scenes. For 2D scenes, the camera reduces to a
    trivial orthographic view (identity rotation, zero translation) and exists
    mainly for interface compatibility.

    Coordinate convention:
        - World frame: right-handed (x right, y up, z out of screen for 2D;
          x right, y down, z forward for 3D — matching OpenCV).
        - Image frame: (u, v) with origin at top-left, u right, v down.

    Attributes:
        fx, fy: Focal lengths in pixels.
        cx, cy: Principal point in pixels.
        R: (3, 3) or (2, 2) world-to-camera rotation matrix.
        t: (3,) or (2,) world-to-camera translation vector.
        width: Image width in pixels.
        height: Image height in pixels.
        spatial_dim: 2 or 3.
        near: Near clipping plane (only used in 3D).
        far: Far clipping plane (only used in 3D).
    """

    fx: float = 500.0
    fy: float = 500.0
    cx: float = 256.0
    cy: float = 256.0
    width: int = 512
    height: int = 512
    spatial_dim: int = 3
    near: float = 0.01
    far: float = 100.0
    R: torch.Tensor = field(default_factory=lambda: torch.eye(3))
    t: torch.Tensor = field(default_factory=lambda: torch.zeros(3))

    @property
    def intrinsic_matrix(self) -> torch.Tensor:
        """(3, 3) camera intrinsic matrix K."""
        K = torch.eye(3)
        K[0, 0] = self.fx
        K[1, 1] = self.fy
        K[0, 2] = self.cx
        K[1, 2] = self.cy
        return K

    @property
    def image_size(self) -> tuple[int, int]:
        """(height, width) tuple."""
        return (self.height, self.width)

    def project(self, points: torch.Tensor) -> torch.Tensor:
        """Project world-space points to pixel coordinates.

        For 3D: full perspective projection via intrinsics.
        For 2D: orthographic (identity) — pixel coords equal world coords
            scaled to image resolution.

        Args:
            points: (N, D) world-space points, D = spatial_dim.

        Returns:
            (N, 2) pixel coordinates (u, v).
        """
        if self.spatial_dim == 2:
            # 2D: trivial mapping, points are already in image plane
            return points[:, :2]

        # 3D: world -> camera -> perspective divide -> pixel
        R = self.R.to(points.device)
        t = self.t.to(points.device)
        p_cam = (R @ points.T).T + t  # (N, 3)

        # Perspective divide
        z = p_cam[:, 2:3].clamp(min=self.near)
        p_ndc = p_cam[:, :2] / z  # (N, 2)

        # Apply intrinsics
        u = self.fx * p_ndc[:, 0] + self.cx
        v = self.fy * p_ndc[:, 1] + self.cy
        return torch.stack([u, v], dim=-1)


class GaussianRenderer(nn.Module):
    """Differentiable Gaussian splatting renderer (skeleton).

    Full implementation requires a CUDA rasterization backend:
        - gsplat (https://github.com/nerfstudio-project/gsplat)
        - diff-gaussian-rasterization (3DGS original)

    The render() call raises NotImplementedError with guidance on alternatives.

    Rendering pipeline (for reference / future implementation):
        1. **Frustum culling**: Discard Gaussians outside the camera frustum.
        2. **3D -> 2D projection**: For each Gaussian, compute 2D mean and
           covariance on the image plane using the EWA splatting Jacobian:
               J = d(project)/d(p_cam)  evaluated at the Gaussian center
               Sigma_2d = J @ Sigma_3d[:2,:2] @ J^T  (approximation)
        3. **Tile assignment**: Divide image into 16x16 tiles. Assign each
           2D Gaussian to all tiles it overlaps (3-sigma bounding box).
        4. **Per-tile sorting**: Sort Gaussians by depth within each tile.
        5. **Alpha compositing**: For each pixel in each tile, accumulate:
               C_pixel = sum_i T_i * alpha_i * c_i
               T_i = prod_{j<i} (1 - alpha_j)
           where alpha_i = opacity_i * G(pixel; mu_i, Sigma_i) and c_i
           is the SH-evaluated color at the view direction.
        6. **Depth rendering**: Same compositing with depth values instead
           of colors.

    For the 2D+T pipeline, skip this module entirely and use ground-truth
    velocity fields via videopde.reconstruction.trainer.create_dummy_trajectories().
    """

    def __init__(self, background_color: tuple[float, ...] = (0.0, 0.0, 0.0)) -> None:
        super().__init__()
        self.register_buffer(
            "background",
            torch.tensor(background_color, dtype=torch.float32),
        )

    def forward(
        self,
        gaussians: dict[str, torch.Tensor],
        camera: Camera,
    ) -> dict[str, torch.Tensor]:
        """Render an image from Gaussian primitives.

        Args:
            gaussians: Dict with:
                'means':       (N, D) Gaussian centers
                'covariances': (N, D, D) covariance matrices
                'opacities':   (N,) opacity values in [0, 1]
                'sh_coeffs':   (N, C, 3) SH coefficients, or None
            camera: Camera parameters for this view.

        Returns:
            Dict with:
                'rgb':   (H, W, 3) rendered color image in [0, 1]
                'depth': (H, W) rendered depth map
                'alpha': (H, W) accumulated opacity mask

        Raises:
            NotImplementedError: Always. See class docstring.
        """
        raise NotImplementedError(
            "Full differentiable Gaussian rendering requires a CUDA rasterization "
            "backend (gsplat or diff-gaussian-rasterization). For 2D+T experiments, "
            "bypass reconstruction and use ground-truth velocity fields directly "
            "via videopde.reconstruction.trainer.create_dummy_trajectories()."
        )
