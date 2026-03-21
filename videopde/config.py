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

    grid_resolution: Tuple[int, ...] = (64, 64)
    """Spatial grid resolution. Length must match spatial_dim (e.g., (64, 64) for 2D)."""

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

    grid_resolution: Tuple[int, ...] = (64, 64)
    """Grid resolution for extracted velocity field. Length determines dimensionality."""

    delta_t_frames: int = 1
    """Frame gap for finite-difference velocity computation. v = (pos[t+delta] - pos[t]) / (delta*dt)."""

    kernel_bandwidth: float = 0.02
    """Bandwidth σ for Gaussian kernel interpolation (physical units). Used when Gaussian scales not available."""

    min_weight: float = 1e-6
    """Minimum total weight at a grid point; below this, velocity is set to zero."""

    chunk_size: int = 8192
    """Number of grid points to process at once during interpolation (memory control)."""


@dataclass
class DenoiserConfig:
    """Configuration for Stage 2b: Physics-informed U-Net denoiser."""

    architecture: str = "unet"
    """Denoiser architecture: 'unet' (2D+T Conv3d), 'factored_3d' (spatial 3D + temporal 1D),
    'slice_3d' (multi-axis 2D slicing). For spatial_dim=2, 'unet' is always used."""

    base_channels: int = 16
    """Base channel count for U-Net. Channel progression: base → 2*base → 4*base → 8*base (bottleneck)."""

    num_levels: int = 3
    """Number of U-Net encoder/decoder levels (3 gives channels [16, 32, 64] with 128 bottleneck)."""

    learning_rate: float = 1e-4
    """Learning rate for denoiser training."""

    num_epochs: int = 100
    """Number of training epochs."""

    noise_levels: Tuple[float, ...] = (0.05, 0.1, 0.15, 0.2)
    """Noise fractions for training data augmentation. Each creates a (noisy, clean) pair."""

    lambda_recon: float = 1.0
    """Weight for reconstruction loss (MSE between denoised and clean GT)."""

    lambda_div: float = 0.001
    """Weight for divergence-free penalty. Raw div loss is ~300x recon scale, so 0.001 keeps it subordinate."""

    lambda_temporal: float = 0.05
    """Weight for temporal total-variation loss. Raw temporal loss is ~15x recon scale."""

    lambda_smooth: float = 1e-5
    """Weight for spatial smoothness (Laplacian penalty). Raw smooth loss is ~57000x recon scale."""

    crop_size: int = 0
    """Spatial patch crop size for 3D training (0 = no cropping). Random crop_size³ patches
    from the full volume each epoch to manage GPU memory."""


@dataclass
class DiscoveryConfig:
    """Configuration for Stage 3: SINDy sparse regression."""

    library_order: int = 2
    """Maximum polynomial order in the candidate library."""

    derivative_order: int = 2
    """Maximum spatial derivative order in the candidate library."""

    include_nonlinear: bool = True
    """Include nonlinear terms (u*du/dx, etc.) in the library."""

    threshold: float = 0.005
    """Sparsity threshold for STLSQ. Must be smaller than the smallest expected
    coefficient (ν=0.01 for Re=100) to avoid thresholding real physics terms."""

    max_iter: int = 50
    """Maximum STLSQ iterations."""

    alpha: float = 1e-6
    """Ridge regularization coefficient. Keep near zero for well-conditioned
    libraries; large alpha biases coefficients toward zero."""

    normalize_columns: bool = False
    """Normalize library columns before regression. Off by default because
    normalization inflates spurious coefficient magnitudes, preventing
    thresholding from eliminating false positives."""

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

    def __post_init__(self) -> None:
        """Validate spatial dimension consistency across config sections."""
        dim = self.data.spatial_dim
        if len(self.data.grid_resolution) != dim:
            raise ValueError(
                f"data.grid_resolution has {len(self.data.grid_resolution)} elements "
                f"but data.spatial_dim={dim}. "
                f"grid_resolution length must equal spatial_dim."
            )
        if len(self.extraction.grid_resolution) != dim:
            raise ValueError(
                f"extraction.grid_resolution has {len(self.extraction.grid_resolution)} elements "
                f"but data.spatial_dim={dim}. "
                f"extraction.grid_resolution length must equal spatial_dim."
            )

    @property
    def spatial_dim(self) -> int:
        """Shortcut to self.data.spatial_dim."""
        return self.data.spatial_dim

    @property
    def n_velocity_components(self) -> int:
        """Number of velocity components (equals spatial_dim: 2 for 2D, 3 for 3D)."""
        return self.data.spatial_dim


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
        # Convert lists to tuples for tuple-typed fields.
        # With `from __future__ import annotations`, f.type is a string,
        # so check the default value type instead.
        for f in dataclasses.fields(cls):
            if f.name in filtered and isinstance(filtered[f.name], list):
                if isinstance(f.default, tuple):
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
