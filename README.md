# VideoPDE

**Discovering Governing Partial Differential Equations from Multi-View Video**

VideoPDE is a research pipeline that recovers the underlying physics (PDEs) governing fluid flow directly from video observations. Given multi-view video of a fluid, it reconstructs the scene, extracts velocity fields, discovers the governing equations via sparse regression, and validates them using physics-informed neural networks.

The system successfully recovers the **2D and 3D incompressible Navier-Stokes equations** from data, including the discovery of **vortex stretching** -- the uniquely 3D mechanism responsible for the turbulent energy cascade.

| Dimension | Equation | F1 | Recall | Key Result |
|-----------|----------|-----|--------|------------|
| 2D | dw/dt = -(u.nabla)w + nu*nabla^2(w) | 1.00 | 1.00 | Perfect recovery at Re=100-1000 |
| 3D | dw_i/dt = -(u.nabla)w_i + **(w.nabla)u_i** + nu*nabla^2(w_i) | 0.80 | 1.00 | All 27 GT terms found including stretching |

## Pipeline Overview

```
Multi-View Video --> 4D Gaussian Reconstruction --> Velocity Extraction + Denoising --> SINDy Discovery --> Forward Validation
```

| Stage | Module | Description |
|-------|--------|-------------|
| 1 | `reconstruction/` | 4D Gaussian Splatting reconstructs dynamic 3D scene from multi-view video |
| 2a | `extraction/` | Nadaraya-Watson kernel regression converts Gaussian trajectories to Eulerian velocity fields |
| 2b | `denoiser/` | Physics-informed denoiser: Conv3d U-Net (2D+T), factored spatial-temporal (3D+T), or multi-axis slice denoiser |
| 3 | `discovery/` | SINDy sparse regression discovers PDEs from a candidate library of differential operators |
| 4 | `validation/` | SIREN-based PINN and spectral forward solver validate discovered equations on held-out data |

All modules are **dimension-agnostic**: the entire pipeline operates in 2D+T or 3D+T controlled by a single `spatial_dim` config field.

## Installation

```bash
pip install -e .
```

Requires Python >= 3.10, PyTorch >= 2.1, NumPy, SciPy, matplotlib, tyro.

## Quick Start

### 2D Pipeline

```bash
# Generate synthetic Navier-Stokes data (Re=100, 128x128, 50 snapshots)
python scripts/generate_synthetic.py --re 100

# Oracle discovery (F1=1.00)
python scripts/run_pipeline.py --config configs/oracle.yaml --oracle --skip-validation --device cpu

# With noise and denoising
python scripts/run_pipeline.py --config configs/synthetic_re100.yaml --oracle --noise-level 0.1 --device cpu
```

### 3D Pipeline

```bash
# Generate 3D data (Re=100, 32^3 grid, 40 snapshots)
python scripts/generate_synthetic.py --spatial-dim 3 --re 100 --n-grid 32 --t-final 2.0 --n-snapshots 40

# Oracle discovery — discovers advection, vortex stretching, and diffusion
python scripts/run_pipeline.py --config configs/synthetic_3d_re100.yaml --oracle --skip-validation --device cpu

# Run 3D ablation study
python scripts/run_ablations.py --ablation 3d_discovery --device cpu

# Generate 3D figures (velocity slices, stretching magnitude)
python scripts/generate_figures.py --figure 3d_velocity_slices,vortex_stretching
```

See [docs/3D.md](docs/3D.md) for a detailed guide to the 3D extension.

### Ablations and Figures

```bash
python scripts/run_ablations.py --ablation all --device cpu     # 2D ablations
python scripts/run_ablations.py --ablation 3d_discovery          # 3D ablation
python scripts/generate_figures.py                               # All figures
```

## Configuration

All configuration is managed via nested dataclasses (`videopde/config.py`) with YAML files and CLI overrides powered by [tyro](https://github.com/brentyi/tyro).

```
configs/
  default.yaml                  # Base 2D configuration
  oracle.yaml                   # 2D oracle mode (Re=100, clean data)
  synthetic_re100.yaml          # 2D Re=100 experiment
  synthetic_re500.yaml          # 2D Re=500 (lower threshold)
  synthetic_re1000.yaml         # 2D Re=1000 (lowest threshold)
  synthetic_3d_re100.yaml       # 3D Re=100, 32^3 test grid
  oracle_3d.yaml                # 3D oracle mode, 64^3
  synthetic_3d_re100_full.yaml  # 3D Re=100, 64^3 publication runs
```

The `spatial_dim` field in `data:` is the master switch: set to `2` for 2D+T or `3` for 3D+T. All downstream modules automatically adapt.

## Project Structure

```
videopde/
  config.py                       # Dataclass config (spatial_dim validation, convenience properties)
  reconstruction/                 # Stage 1: 4D Gaussian Splatting
  extraction/                     # Stage 2a: Velocity extraction (dimension-agnostic)
  denoiser/
    unet.py                       # PhysicsDenoiserUNet (2D+T)
                                  # SpatioTemporalDenoiser3D (3D+T, factored spatial+temporal)
                                  # SliceDenoiser3D (3D+T, multi-axis 2D slicing)
    losses.py                     # Physics-aware loss (divergence-free + temporal + smooth)
    trainer.py                    # Architecture selection, 3D spatial cropping
  discovery/
    library.py                    # Candidate library: 2D (10 terms) and 3D (55 terms with stretching)
    sindy.py                      # STLSQ, Weak-form, Ensemble SINDy
    symbolic.py                   # Symbolic output, PINN residual, PDE identification
  validation/
    pinn.py                       # SIREN + ValidationPINN (3+1D or 4+1D inputs)
    compare.py                    # Metrics + energy spectrum (radial rings / spherical shells)
  utils/
    ns_solver.py                  # 2D spectral NS solver (vorticity-streamfunction, FFT+RK4)
    ns_solver_3d.py               # 3D spectral NS solver (velocity-pressure, Leray projection)
    solver_factory.py             # get_solver(spatial_dim, Re, N_grid)
    derivatives.py                # Finite-difference operators (numpy + torch, 2D/3D)
    data_loader.py                # SyntheticDataset (auto-detects 2D/3D from NPZ)
    synthetic_renderer.py         # save/load_ground_truth (backward-compatible key format)
    grid.py                       # Grid building, regridding (N-dimensional)

scripts/
  generate_synthetic.py           # --spatial-dim 2|3, auto grid selection
  run_pipeline.py                 # Full pipeline (auto 3D path from config)
  run_ablations.py                # 5 ablations + 3d_discovery
  generate_figures.py             # 2D + 3D figures

data/synthetic/
  re100/ground_truth.npz          # 2D, 128x128
  re500/ground_truth.npz          # 2D, 256x256
  re1000/ground_truth.npz         # 2D, 256x256
  3d_re100/ground_truth.npz       # 3D, 32x32x32
```

## Discovery Methods

### SINDy Sparse Regression
Three discovery algorithms operating on a candidate library of differential terms:

- **STLSQ** (Sequential Thresholded Least Squares) -- standard SINDy sparse regression
- **Ensemble SINDy** -- bagged STLSQ with inclusion probability for robust term selection
- **Weak-form SINDy** -- integration against smooth test functions for noise robustness

### Vorticity Form (Recommended)

**2D**: Scalar vorticity, 10-term library, 4 ground-truth terms:
```
dw/dt = -(u*dw/dx + v*dw/dy) + nu*(d2w/dx2 + d2w/dy2)
```

**3D**: Vector vorticity, 55-term shared library, 9 ground-truth terms per equation:
```
dw_i/dt = -(u*dw_i/dx + v*dw_i/dy + w*dw_i/dz)      advection
        + (w_x*du_i/dx + w_y*du_i/dy + w_z*du_i/dz)  vortex stretching (3D only)
        + nu*(d2w_i/dx2 + d2w_i/dy2 + d2w_i/dz2)     diffusion
```

The vortex stretching term `(w.nabla)u` is the key 3D physics -- it drives the energy cascade in turbulence and does not exist in 2D. Discovering it from data is a significant result.

## Key Results

### 2D Navier-Stokes

| Configuration | F1 | Recall | Max Coeff Error |
|--------------|-----|--------|-----------------|
| Re=100, oracle, STLSQ | 1.00 | 1.00 | < 1% |
| Re=500, oracle, STLSQ | 1.00 | 1.00 | < 5% |
| Re=1000, oracle, STLSQ | 1.00 | 1.00 | varies |

### 3D Navier-Stokes

| Component | F1 | Recall | Advection | Stretching | Diffusion |
|-----------|-----|--------|-----------|------------|-----------|
| omega_x | 0.82 | 1.00 | -1.01 | +0.97 | ~0.01 |
| omega_y | 0.82 | 1.00 | -1.03 | +0.97 | ~0.01 |
| omega_z | 0.75 | 1.00 | -1.00 | +1.01 | ~0.01 |

All 27 ground-truth terms (9 per equation) are discovered with Recall=1.00. The FP terms (F1 < 1.0) are small-coefficient numerical artifacts from the coarse 32^3 grid with finite-difference derivatives.

## Tests

```bash
# 2D oracle pipeline (must give F1=1.00)
python scripts/run_pipeline.py --config configs/oracle.yaml --oracle --skip-validation --device cpu

# 3D oracle pipeline
python scripts/run_pipeline.py --config configs/synthetic_3d_re100.yaml --oracle --skip-validation --device cpu

# PINN validation tests
python tests/test_pinn.py
```

## License

MIT
