"""Generate synthetic Navier-Stokes data for benchmarking.

Runs the 2D incompressible NS solver with configurable Reynolds number
and saves velocity/pressure fields to disk.

Usage:
    python scripts/generate_synthetic.py --config configs/synthetic_re100.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    """Generate synthetic data from config."""
    # TODO: Implement synthetic data generation:
    #   1. Parse args (config path)
    #   2. Load config via load_config()
    #   3. Create NavierStokesSolver with config.data parameters
    #   4. Initialize flow (Taylor-Green or random vortices)
    #   5. Run solver for config.data.time_steps
    #   6. Save velocity fields as .npz:
    #       - u: (T, Ny, Nx) x-velocity
    #       - v: (T, Ny, Nx) y-velocity
    #       - p: (T, Ny, Nx) pressure
    #       - t: (T,) time array
    #       - metadata: resolution, domain_size, Re, dt
    #   7. Print summary statistics
    pass


if __name__ == "__main__":
    main()
