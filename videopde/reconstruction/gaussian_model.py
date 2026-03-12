"""4D Gaussian Splatting model for dynamic scene reconstruction.

Represents a scene as a set of N anisotropic Gaussian primitives, each with:
    - Position mu in R^D (D = spatial_dim, 2 or 3)
    - Rotation quaternion q in R^4 (general representation; in 2D only the
      single in-plane rotation axis is active, but keeping 4D avoids special-
      casing and matches the 3D pipeline)
    - Log-scale s in R^D (exp(s) gives axis-aligned scales before rotation)
    - Opacity logit alpha in R (sigmoid -> [0, 1])
    - SH coefficients for view-dependent color (optional, degree configurable)

Temporal dynamics are handled externally by a DeformationMLP that predicts
per-Gaussian offsets at each timestep.

The math-only helpers (quaternion_to_rotation_matrix, build_covariance) are
fully implemented and dimension-agnostic.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from videopde.config import ReconstructionConfig


# ======================================================================
# Pure-math helpers (fully implemented, no rendering dependency)
# ======================================================================


def quaternion_to_rotation_matrix(
    q: torch.Tensor,
    spatial_dim: int = 3,
) -> torch.Tensor:
    """Convert unit quaternions to rotation matrices.

    Uses the Shuster convention: q = (w, x, y, z) with w = cos(theta/2).
    Quaternions are normalized internally so the caller need not pre-normalize.

    For spatial_dim=3, returns full 3x3 rotation matrices.
    For spatial_dim=2, extracts the upper-left 2x2 block (in-plane rotation
    about the z-axis), which is the only physical rotation in a 2D scene.

    Args:
        q: (N, 4) quaternion tensor [w, x, y, z].
        spatial_dim: 2 or 3.

    Returns:
        (N, D, D) rotation matrices where D = spatial_dim.
    """
    # Normalize
    q = q / (q.norm(dim=-1, keepdim=True) + 1e-8)
    w, x, y, z = q.unbind(dim=-1)

    # Full 3x3 rotation matrix (Hamilton convention)
    R = torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(-1, 3, 3)

    if spatial_dim == 2:
        return R[:, :2, :2]
    return R


def build_covariance(
    log_scales: torch.Tensor,
    quaternions: torch.Tensor,
    spatial_dim: int = 3,
) -> torch.Tensor:
    """Build covariance matrices from scale and rotation parameters.

    Sigma = R @ S @ S^T @ R^T  where S = diag(exp(log_scales)).

    This parameterization guarantees Sigma is symmetric positive semi-definite
    regardless of parameter values, which is essential for representing valid
    Gaussian distributions.

    Args:
        log_scales: (N, D) log of axis-aligned scales, D = spatial_dim.
        quaternions: (N, 4) rotation quaternions.
        spatial_dim: 2 or 3.

    Returns:
        (N, D, D) covariance matrices.
    """
    R = quaternion_to_rotation_matrix(quaternions, spatial_dim)  # (N, D, D)
    scales = torch.exp(log_scales)  # (N, D)

    # S as diagonal: (N, D, D)
    S = torch.diag_embed(scales)

    # Sigma = R @ S @ S^T @ R^T = R @ S^2 @ R^T  (since S is diagonal)
    RS = R @ S  # (N, D, D)
    return RS @ RS.transpose(-1, -2)


# ======================================================================
# Gaussian model
# ======================================================================


class GaussianModel(nn.Module):
    """Set of anisotropic Gaussian primitives for scene representation.

    Parameters are stored in their *unconstrained* form (log-scales, logit-
    opacities, un-normalized quaternions) so that gradient-based optimization
    has no bounds to enforce.  Constrained values are exposed via properties.

    Attributes:
        _means:       (N, D) canonical Gaussian centers.
        _log_scales:  (N, D) log axis-aligned scales.
        _quaternions: (N, 4) un-normalized rotation quaternions.
        _opacity_logits: (N,) logit opacities.
        _sh_coeffs:   (N, C, 3) spherical harmonics coefficients, or None.
    """

    def __init__(
        self,
        num_points: int = 50_000,
        spatial_dim: int = 3,
        sh_degree: int = 3,
    ) -> None:
        """
        Args:
            num_points: Number of Gaussian primitives.
            spatial_dim: Spatial dimensionality (2 or 3).
            sh_degree: Spherical harmonics degree for color (0 = DC only).
                Set to 0 or None to disable SH (e.g. for 2D experiments).
        """
        super().__init__()
        self.num_points = num_points
        self.spatial_dim = spatial_dim
        self.sh_degree = sh_degree

        D = spatial_dim

        # --- Positions: uniform random in [0, 1]^D ---
        self._means = nn.Parameter(torch.rand(num_points, D))

        # --- Log-scales: initialized so exp(s) ~ 0.01 (small Gaussians) ---
        self._log_scales = nn.Parameter(
            torch.full((num_points, D), math.log(0.01))
        )

        # --- Quaternions: identity rotation [1, 0, 0, 0] ---
        q_init = torch.zeros(num_points, 4)
        q_init[:, 0] = 1.0
        self._quaternions = nn.Parameter(q_init)

        # --- Opacity logits: sigmoid(logit) ~ 0.5 → logit = 0 ---
        self._opacity_logits = nn.Parameter(torch.zeros(num_points))

        # --- SH coefficients ---
        if sh_degree > 0:
            n_sh = (sh_degree + 1) ** 2
            sh_init = torch.zeros(num_points, n_sh, 3)
            # Initialize DC component to 0.5 (mid-gray)
            sh_init[:, 0, :] = 0.5
            self._sh_coeffs = nn.Parameter(sh_init)
        else:
            self._sh_coeffs = None

    # ------------------------------------------------------------------
    # Constrained properties
    # ------------------------------------------------------------------

    @property
    def means(self) -> torch.Tensor:
        """(N, D) canonical Gaussian centers (unconstrained)."""
        return self._means

    @property
    def scales(self) -> torch.Tensor:
        """(N, D) positive axis-aligned scales: exp(log_scales)."""
        return torch.exp(self._log_scales)

    @property
    def opacities(self) -> torch.Tensor:
        """(N,) opacity values in (0, 1): sigmoid(logit)."""
        return torch.sigmoid(self._opacity_logits)

    @property
    def rotations(self) -> torch.Tensor:
        """(N, D, D) rotation matrices from quaternions."""
        return quaternion_to_rotation_matrix(self._quaternions, self.spatial_dim)

    @property
    def covariances(self) -> torch.Tensor:
        """(N, D, D) covariance matrices: R @ S^2 @ R^T."""
        return build_covariance(
            self._log_scales, self._quaternions, self.spatial_dim
        )

    # ------------------------------------------------------------------
    # Adaptive density control (skeleton)
    # ------------------------------------------------------------------

    def densify_and_prune(
        self,
        grad_threshold: float = 0.0002,
        min_opacity: float = 0.005,
        max_screen_size: float | None = None,
    ) -> dict[str, int]:
        """Adaptive density control: clone small, split large, prune faint.

        This is the key mechanism for adapting the Gaussian count during
        optimization. It runs periodically (e.g. every 500 iterations).

        Algorithm:
            1. Accumulate mean positional gradient magnitudes over recent
               iterations (stored externally; this method uses the current
               gradient snapshot).

            2. **Clone** — Gaussians with high positional gradient AND small
               scale (below median): duplicate them with a small random offset.
               These are under-reconstructed regions needing more coverage.

            3. **Split** — Gaussians with high positional gradient AND large
               scale (above median): replace each with two Gaussians at half
               scale, offset along the gradient direction. These are over-
               extended Gaussians covering too much scene area.

            4. **Prune** — Remove Gaussians whose opacity has dropped below
               min_opacity. Also optionally remove Gaussians that are too large
               in screen space (max_screen_size).

            5. Update all nn.Parameter tensors (means, log_scales, quaternions,
               opacity_logits, sh_coeffs) by concatenating/masking.

        Args:
            grad_threshold: Minimum gradient magnitude to trigger clone/split.
            min_opacity: Opacity below which Gaussians are pruned.
            max_screen_size: Maximum screen-space extent for pruning (optional).

        Returns:
            Dict with counts: {'cloned': int, 'split': int, 'pruned': int}.
        """
        # TODO: Implement when full reconstruction training is needed.
        # For 2D+T experiments, reconstruction is bypassed.
        raise NotImplementedError(
            "Adaptive density control is not yet implemented. "
            "For 2D+T experiments, use create_dummy_trajectories() from "
            "videopde.reconstruction.trainer to bypass reconstruction."
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        deformation_deltas: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return Gaussian parameters, optionally deformed.

        In the canonical frame (no deformation), simply activates stored
        parameters. When deformation_deltas are provided (from a
        DeformationMLP), they are added before activation.

        Args:
            deformation_deltas: Optional dict from DeformationMLP.forward()
                with keys 'delta_means', 'delta_scales', 'delta_rotations',
                'delta_opacity'. Any missing key means no deformation for that
                attribute.

        Returns:
            Dict with activated parameters:
                'means':       (N, D)
                'covariances': (N, D, D)
                'opacities':   (N,)
                'sh_coeffs':   (N, C, 3) or None
        """
        means = self._means
        log_scales = self._log_scales
        quats = self._quaternions
        opacity_logits = self._opacity_logits

        if deformation_deltas is not None:
            if "delta_means" in deformation_deltas:
                means = means + deformation_deltas["delta_means"]
            if "delta_scales" in deformation_deltas:
                log_scales = log_scales + deformation_deltas["delta_scales"]
            if "delta_rotations" in deformation_deltas:
                quats = quats + deformation_deltas["delta_rotations"]
            if "delta_opacity" in deformation_deltas:
                opacity_logits = opacity_logits + deformation_deltas["delta_opacity"]

        return {
            "means": means,
            "covariances": build_covariance(log_scales, quats, self.spatial_dim),
            "opacities": torch.sigmoid(opacity_logits),
            "sh_coeffs": self._sh_coeffs,
        }

    def __repr__(self) -> str:
        return (
            f"GaussianModel(N={self.num_points}, dim={self.spatial_dim}, "
            f"sh_degree={self.sh_degree})"
        )
