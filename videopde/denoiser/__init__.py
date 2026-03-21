"""Stage 2b: Physics-informed velocity field denoising."""

from videopde.denoiser.losses import PhysicsAwareLoss
from videopde.denoiser.trainer import DenoiserTrainer
from videopde.denoiser.unet import (
    PhysicsDenoiserUNet,
    SimpleConvDenoiser,
    SliceDenoiser3D,
    SpatioTemporalDenoiser3D,
    count_parameters,
)

__all__ = [
    "PhysicsDenoiserUNet",
    "SimpleConvDenoiser",
    "SpatioTemporalDenoiser3D",
    "SliceDenoiser3D",
    "PhysicsAwareLoss",
    "DenoiserTrainer",
    "count_parameters",
]
