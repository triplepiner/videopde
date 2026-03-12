"""Generate publication-quality figures.

Creates all figures for the paper from saved experiment outputs:
- Fig 1: Pipeline overview (schematic, not generated here)
- Fig 2: Velocity field comparison (noisy vs. denoised vs. ground truth)
- Fig 3: Discovered PDE coefficients vs. true coefficients
- Fig 4: PINN validation (predicted vs. observed fields)
- Fig 5: Energy spectra comparison
- Fig 6: Ablation results (bar charts / tables)

Usage:
    python scripts/generate_figures.py
"""

from __future__ import annotations

from pathlib import Path


def main() -> None:
    """Generate all figures."""
    # TODO: Implement figure generation:
    #   1. Load experiment results from outputs/
    #   2. Generate each figure using videopde.utils.visualization
    #   3. Save to outputs/figures/ as PDF and PNG
    #   4. Print paths to generated figures
    pass


if __name__ == "__main__":
    main()
