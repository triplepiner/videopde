"""Run the full VideoPDE pipeline.

Executes all 4 stages sequentially:
1. Reconstruction (4D Gaussian Splatting) — or skip for oracle/synthetic
2. Velocity extraction + denoising
3. SINDy discovery
4. PINN validation

Usage:
    python scripts/run_pipeline.py --config configs/default.yaml
    python scripts/run_pipeline.py --config configs/oracle.yaml  # skip stages 1-2
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    """Run the full pipeline."""
    # TODO: Implement pipeline orchestration:
    #   1. Parse args, load config
    #   2. Set random seeds (torch, numpy)
    #   3. Create output directory
    #   4. If not oracle mode:
    #       a. Stage 1: Train 4D Gaussian Splatting reconstruction
    #       b. Stage 2a: Extract velocity fields from Gaussians
    #       c. Stage 2b: Denoise velocity fields
    #   5. If oracle mode:
    #       Load ground-truth velocity from data_dir
    #   6. Stage 3: Build candidate library, run SINDy
    #       - Compute derivatives
    #       - Build library
    #       - Subsample
    #       - Fit sparse regression
    #       - Print discovered equations
    #   7. Stage 4: Train PINN with discovered PDE
    #       - Build PDE residual function from discovered coefficients
    #       - Train PINN
    #       - Compute validation metrics
    #   8. Save results and figures
    #   9. Optionally log to wandb
    pass


if __name__ == "__main__":
    main()
