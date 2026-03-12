# VideoPDE

Discovering governing partial differential equations from multi-view video.

## Pipeline

The project implements a 4-stage pipeline:

1. **Video Reconstruction** — 4D Gaussian Splatting reconstructs a dynamic 3D scene from multi-view video
2. **Velocity Field Extraction + Denoising** — extract velocity fields from Gaussians, then denoise with a physics-informed U-Net
3. **Sparse Regression (SINDy)** — discover candidate PDEs via sparse regression over a library of differential operators
4. **PINN Forward Validation** — validate discovered equations by training a Physics-Informed Neural Network and comparing against observed dynamics

All modules are dimension-agnostic (2D+T by default, extensible to 3D+T via config).

## Installation

```bash
pip install -e .
```

## Quick Start

```bash
# Generate synthetic data (Navier-Stokes, Re=100)
python scripts/generate_synthetic.py --config configs/synthetic_re100.yaml

# Run the full pipeline
python scripts/run_pipeline.py --config configs/default.yaml

# Run ablation experiments
python scripts/run_ablations.py

# Generate paper figures
python scripts/generate_figures.py
```

## Configuration

Configs live in `configs/`. Override any parameter via CLI (powered by `tyro`):

```bash
python scripts/run_pipeline.py --config configs/default.yaml --data.reynolds-number 500
```

## Project Structure

```
videopde/
├── config.py              # Dataclass config system
├── reconstruction/        # Stage 1: 4D Gaussian Splatting
├── extraction/            # Stage 2a: Velocity field extraction
├── denoiser/              # Stage 2b: Physics-informed denoising
├── discovery/             # Stage 3: SINDy sparse regression
├── validation/            # Stage 4: PINN forward validation
└── utils/                 # Shared utilities
```
