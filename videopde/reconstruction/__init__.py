"""Stage 1: Video reconstruction via 4D Gaussian Splatting."""

from videopde.reconstruction.deformation import DeformationMLP, SinusoidalEncoding
from videopde.reconstruction.gaussian_model import (
    GaussianModel,
    build_covariance,
    quaternion_to_rotation_matrix,
)
from videopde.reconstruction.losses import ReconstructionLoss
from videopde.reconstruction.renderer import Camera, GaussianRenderer
from videopde.reconstruction.trainer import (
    ReconstructionTrainer,
    create_dummy_trajectories,
    extract_trajectories,
)

__all__ = [
    "GaussianModel",
    "quaternion_to_rotation_matrix",
    "build_covariance",
    "DeformationMLP",
    "SinusoidalEncoding",
    "GaussianRenderer",
    "Camera",
    "ReconstructionLoss",
    "ReconstructionTrainer",
    "create_dummy_trajectories",
    "extract_trajectories",
]
