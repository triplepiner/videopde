"""Dataclass-based configuration system for VideoPDE.

Supports YAML loading, serialization, and tyro CLI overrides.
Usage:
    cfg = load_config("configs/default.yaml")
    # or via CLI:
    cfg = tyro.cli(PipelineConfig)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Tuple

import yaml


@dataclass
class DataConfig:
    """Configuration for data and simulation parameters."""

    spatial_dim: int = 2
    """Spatial dimensionality (2 for 2D+T, 3 for 3D+T). Single source of truth for all modules."""

    grid_resolution: Tuple[int, ...] = (128, 128)
    """Spatial grid resolution. Length must match spatial_dim (e.g., (128, 128) for 2D)."""

    time_steps: int = 200
    """Number of temporal snapshots."""

    dt: float = 0.01
    """Time step between snapshots (seconds)."""

    reynolds_number: float = 100.0
    """Reynolds number for synthetic Navier-Stokes data."""

    domain_size: Tuple[float, ...] = (1.0, 1.0)
    """Physical domain size per spatial dimension."""

    data_dir: str = "data/synthetic"
    """Path to data directory."""

    num_cameras: int = 4
    """Number of camera views for multi-view reconstruction."""


@dataclass
class ReconstructionConfig:
    """Configuration for Stage 1: 4D Gaussian Splatting reconstruction."""

    num_gaussians: int = 50_000
    """Initial number of Gaussian primitives."""

    sh_degree: int = 3
    """Spherical harmonics degree for color representation."""

    deformation_hidden_dim: int = 256
    """Hidden dimension of the temporal deformation MLP."""

    deformation_num_layers: int = 6
    """Number of layers in the deformation MLP."""

    learning_rate: float = 1e-3
    """Learning rate for reconstruction optimization."""

    num_iterations: int = 30_000
    """Number of optimization iterations."""

    densify_interval: int = 500
    """Interval (in iterations) for Gaussian densification/pruning."""

    lambda_photo: float = 1.0
    """Weight for photometric (L1 + SSIM) loss."""

    lambda_reg: float = 0.01
    """Weight for regularization losses."""


@dataclass
class ExtractionConfig:
    """Configuration for Stage 2a: Velocity field extraction from Gaussians."""

    method: Literal["gaussian_derivative", "finite_difference"] = "gaussian_derivative"
    """Velocity extraction method."""

    kernel_size: int = 5
    """Kernel size for Gaussian-to-grid splatting."""

    sigma: float = 1.0
    """Bandwidth for kernel density estimation."""


@dataclass
class DenoiserConfig:
    """Configuration for Stage 2b: Physics-informed U-Net denoiser."""

    base_channels: int = 64
    """Base channel count for U-Net (doubled at each downsampling level)."""

    num_levels: int = 4
    """Number of U-Net encoder/decoder levels."""

    learning_rate: float = 1e-4
    """Learning rate for denoiser training."""

    num_epochs: int = 100
    """Number of training epochs."""

    lambda_recon: float = 1.0
    """Weight for reconstruction loss (MSE between denoised and input)."""

    lambda_div: float = 0.1
    """Weight for divergence-free penalty (for incompressible flows)."""

    lambda_temporal: float = 0.05
    """Weight for temporal consistency loss."""

    lambda_smooth: float = 0.01
    """Weight for spatial smoothness regularization."""


@dataclass
class DiscoveryConfig:
    """Configuration for Stage 3: SINDy sparse regression."""

    library_order: int = 2
    """Maximum polynomial order in the candidate library."""

    derivative_order: int = 2
    """Maximum spatial derivative order in the candidate library."""

    include_nonlinear: bool = True
    """Include nonlinear terms (u*du/dx, etc.) in the library."""

    threshold: float = 0.1
    """Sparsity threshold for sequential thresholded least squares (STLSQ)."""

    max_iter: int = 50
    """Maximum STLSQ iterations."""

    alpha: float = 0.05
    """Ridge regularization coefficient."""

    normalize_columns: bool = True
    """Normalize library columns before regression."""

    num_subsamples: int = 10_000
    """Number of spatiotemporal points to subsample for regression."""


@dataclass
class ValidationConfig:
    """Configuration for Stage 4: PINN forward validation."""

    hidden_dim: int = 256
    """Hidden dimension of the SIREN network."""

    num_layers: int = 5
    """Number of SIREN hidden layers."""

    omega_0: float = 30.0
    """SIREN frequency scaling parameter for the first layer."""

    learning_rate: float = 1e-4
    """PINN training learning rate."""

    num_iterations: int = 20_000
    """Number of PINN training iterations."""

    num_collocation: int = 10_000
    """Number of collocation points for PDE residual loss."""

    lambda_data: float = 1.0
    """Weight for data-fitting loss."""

    lambda_pde: float = 1.0
    """Weight for PDE residual loss."""

    lambda_bc: float = 0.1
    """Weight for boundary condition loss."""


@dataclass
class PipelineConfig:
    """Top-level configuration nesting all pipeline stages."""

    data: DataConfig = field(default_factory=DataConfig)
    reconstruction: ReconstructionConfig = field(default_factory=ReconstructionConfig)
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    denoiser: DenoiserConfig = field(default_factory=DenoiserConfig)
    discovery: DiscoveryConfig = field(default_factory=DiscoveryConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)

    experiment_name: str = "default"
    """Name for this experiment run (used for logging and output dirs)."""

    output_dir: str = "outputs"
    """Base output directory."""

    seed: int = 42
    """Global random seed."""

    device: str = "cuda"
    """Compute device ('cuda' or 'cpu')."""

    use_wandb: bool = False
    """Enable Weights & Biases logging."""


def load_config(path: str | Path) -> PipelineConfig:
    """Load a PipelineConfig from a YAML file, merging with defaults.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        PipelineConfig with YAML values overriding defaults.
    """
    path = Path(path)
    with open(path) as f:
        raw = yaml.safe_load(f) or {}

    # TODO: Recursively merge raw dict into dataclass defaults.
    #       For each nested config (data, reconstruction, etc.),
    #       extract the sub-dict and pass as kwargs to the dataclass constructor.
    #       Handle missing keys gracefully by falling back to defaults.

    def _build_dataclass(cls, data: dict):
        """Construct a dataclass from a dict, ignoring unknown keys."""
        import dataclasses

        field_names = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in field_names}
        # Convert lists to tuples for tuple-typed fields
        for f in dataclasses.fields(cls):
            if f.name in filtered and hasattr(f.type, "__origin__"):
                if getattr(f.type, "__origin__", None) is tuple:
                    filtered[f.name] = tuple(filtered[f.name])
        return cls(**filtered)

    nested_configs = {
        "data": DataConfig,
        "reconstruction": ReconstructionConfig,
        "extraction": ExtractionConfig,
        "denoiser": DenoiserConfig,
        "discovery": DiscoveryConfig,
        "validation": ValidationConfig,
    }

    kwargs = {}
    for key, cls in nested_configs.items():
        if key in raw:
            kwargs[key] = _build_dataclass(cls, raw.pop(key))

    # Remaining top-level keys go to PipelineConfig
    for k, v in raw.items():
        kwargs[k] = v

    return PipelineConfig(**kwargs)


def save_config(cfg: PipelineConfig, path: str | Path) -> None:
    """Serialize a PipelineConfig to a YAML file.

    Args:
        cfg: The pipeline configuration to save.
        path: Output file path.
    """
    import dataclasses

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _to_dict(obj):
        if dataclasses.is_dataclass(obj):
            result = {}
            for f in dataclasses.fields(obj):
                value = getattr(obj, f.name)
                result[f.name] = _to_dict(value)
            return result
        elif isinstance(obj, tuple):
            return list(obj)
        return obj

    with open(path, "w") as f:
        yaml.dump(_to_dict(cfg), f, default_flow_style=False, sort_keys=False)
