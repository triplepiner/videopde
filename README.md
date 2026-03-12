# VideoPDE

**Discovering Governing Partial Differential Equations from Multi-View Video**

VideoPDE is a research pipeline that recovers the underlying physics (PDEs) governing fluid flow directly from video observations. Given multi-view video of a fluid, it reconstructs the scene, extracts velocity fields, discovers the governing equations via sparse regression, and validates them using physics-informed neural networks.

The system successfully recovers the 2D incompressible Navier-Stokes equations at Reynolds numbers from 100 to 1000 with F1 = 1.00 on clean oracle data.

## Pipeline Overview

```
Multi-View Video → 4D Gaussian Reconstruction → Velocity Extraction + Denoising → SINDy Discovery → PINN Validation
```

| Stage | Module | Description |
|-------|--------|-------------|
| 1 | `reconstruction/` | 4D Gaussian Splatting reconstructs dynamic 3D scene from multi-view video |
| 2a | `extraction/` | Nadaraya-Watson kernel regression converts Gaussian trajectories to Eulerian velocity fields |
| 2b | `denoiser/` | Physics-informed 3D U-Net denoises velocity fields (divergence-free + temporal smoothness) |
| 3 | `discovery/` | SINDy sparse regression discovers PDEs from a candidate library of differential operators |
| 4 | `validation/` | SIREN-based PINN validates discovered equations by forward prediction on held-out data |

All modules are dimension-agnostic (2D+T by default, extensible to 3D+T via config).

## Installation

```bash
pip install -e .
```

Requires Python >= 3.10, PyTorch >= 2.1, NumPy, SciPy, PySINDy, matplotlib, tyro.

## Quick Start

```bash
# Generate synthetic Navier-Stokes data (Re=100, 64x64 grid, 50 snapshots)
python scripts/generate_synthetic.py --reynolds 100

# Run full pipeline with oracle velocity (skip reconstruction)
python scripts/run_pipeline.py --config configs/oracle.yaml --oracle --device cpu

# Run pipeline with PINN validation
python scripts/run_pipeline.py --config configs/oracle.yaml --oracle --device cpu

# Skip PINN validation for faster iteration
python scripts/run_pipeline.py --config configs/oracle.yaml --oracle --skip-validation --device cpu

# Add noise and test denoising
python scripts/run_pipeline.py --config configs/synthetic_re100.yaml --oracle --noise-level 0.1 --device cpu

# Run ablation experiments
python scripts/run_ablations.py --ablation sindy --device cpu
python scripts/run_ablations.py --ablation all --device cpu

# Generate publication figures
python scripts/generate_figures.py
```

## Configuration

All configuration is managed via nested dataclasses (`videopde/config.py`) with YAML files and CLI overrides powered by [tyro](https://github.com/brentyi/tyro).

```bash
# Override any parameter via CLI
python scripts/run_pipeline.py --config configs/default.yaml --data.reynolds-number 500 --discovery.threshold 0.001

# Available configs
configs/
  default.yaml           # Base configuration
  oracle.yaml            # Oracle mode (Re=100, clean data)
  synthetic_re100.yaml   # Re=100 experiment
  synthetic_re500.yaml   # Re=500 experiment (lower threshold)
  synthetic_re1000.yaml  # Re=1000 experiment (lowest threshold)
```

Key configuration sections: `data`, `reconstruction`, `extraction`, `denoiser`, `discovery`, `validation`.

## Project Structure

```
videopde/
├── __init__.py
├── config.py                    # Dataclass config system (6 nested configs + YAML loader)
├── reconstruction/              # Stage 1: 4D Gaussian Splatting
│   ├── gaussian_model.py        #   Gaussian primitive representation
│   ├── deformation.py           #   Temporal deformation MLP
│   ├── renderer.py              #   Differentiable rendering
│   ├── losses.py                #   Photometric + regularization losses
│   └── trainer.py               #   Training loop
├── extraction/                  # Stage 2a: Velocity extraction
│   └── velocity_field.py        #   Nadaraya-Watson kernel regression
├── denoiser/                    # Stage 2b: Physics-informed denoising
│   ├── unet.py                  #   3D U-Net + SimpleConvDenoiser baseline
│   ├── losses.py                #   Physics-aware loss (divergence + temporal + smooth)
│   └── trainer.py               #   Training loop with noise augmentation
├── discovery/                   # Stage 3: SINDy equation discovery
│   ├── library.py               #   Candidate function library (velocity + vorticity forms)
│   ├── sindy.py                 #   STLSQ, Weak-form, Ensemble SINDy
│   └── symbolic.py              #   Symbolic output, PINN residual generation, PDE ID
├── validation/                  # Stage 4: PINN forward validation
│   ├── pinn.py                  #   SIREN network + ValidationPINN
│   └── compare.py               #   Metrics (MSE, RMSE, L2, PSNR, F1) + PipelineValidator
└── utils/                       # Shared utilities
    ├── ns_solver.py             #   Spectral NS solver (FFT + RK4 + 2/3 dealiasing)
    ├── derivatives.py           #   Finite-difference operators (numpy + torch)
    ├── grid.py                  #   Grid building and regridding
    ├── data_loader.py           #   Data loading utilities
    ├── synthetic_renderer.py    #   Multi-view camera rendering
    └── visualization.py         #   Plotting helpers

scripts/
├── generate_synthetic.py        # Generate NS simulation data
├── run_pipeline.py              # Full 7-stage pipeline (tyro CLI)
├── run_ablations.py             # 5 ablation experiments
└── generate_figures.py          # 6 publication-quality figures

tests/
├── test_pinn.py                 # 6 PINN tests (architecture, residual, training, metrics, validator, vorticity)
├── test_sindy.py                # SINDy test stubs
├── test_denoiser.py             # Denoiser test stubs
├── test_extraction.py           # Extraction test stubs
└── test_pipeline.py             # Pipeline integration test stubs

configs/
├── default.yaml
├── oracle.yaml
├── synthetic_re100.yaml
├── synthetic_re500.yaml
└── synthetic_re1000.yaml

data/synthetic/
├── re100/ground_truth.npz       # 64x64, 50 snapshots, multi-mode IC
├── re500/ground_truth.npz
└── re1000/ground_truth.npz
```

## Discovery Methods

### SINDy Sparse Regression
Three discovery algorithms, all operating on a candidate library of differential terms:

- **STLSQ** (Sequential Thresholded Least Squares) -- standard SINDy sparse regression
- **Ensemble SINDy** -- bagged STLSQ with inclusion probability thresholding for robust term selection
- **Weak-form SINDy** -- integration against smooth test functions for noise-robust discovery

### Vorticity Form (Recommended)
The pipeline defaults to vorticity-form discovery (`--vorticity-form`), which targets the pressure-free vorticity equation:

```
domega/dt = -(u*domega/dx + v*domega/dy) + nu*(d2omega/dx2 + d2omega/dy2)
```

This eliminates pressure gradient terms that cannot be recovered from velocity data alone.

## Validation

### PINN Forward Validation
The discovered PDE is validated by training a SIREN (Sinusoidal Representation Network) as a Physics-Informed Neural Network:

- Network satisfies the discovered PDE residual at collocation points
- Fits initial conditions from observed velocity
- Predicts on held-out timesteps for comparison
- Reports MSE, RMSE, relative L2, PSNR, correlation, energy spectrum error

### Structure Metrics
- **Precision**: fraction of discovered terms that are in ground truth
- **Recall**: fraction of ground truth terms that were discovered
- **F1 Score**: harmonic mean of precision and recall
- **Coefficient Error**: per-term relative error of discovered coefficients

## Key Results

On synthetic 2D Navier-Stokes data with multi-mode initial conditions:

| Configuration | F1 Score | Max Coeff Error |
|--------------|----------|-----------------|
| Re=100, oracle, STLSQ | 1.00 | < 1% |
| Re=500, oracle, STLSQ | 1.00 | < 5% |
| Re=1000, oracle, STLSQ | 1.00 | varies |
| Re=100, 10% noise, STLSQ | degraded | higher |

## Tests

```bash
# PINN validation tests (6 tests)
python tests/test_pinn.py

# Full pipeline integration test
python scripts/run_pipeline.py --config configs/oracle.yaml --oracle --device cpu
```

## License

MIT
