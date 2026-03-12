"""Run ablation experiments.

Systematically evaluates the impact of:
- Reynolds number: Re = {100, 500, 1000}
- Denoiser: with/without physics-informed denoising
- Library complexity: polynomial order, derivative order
- SINDy threshold: sensitivity to sparsity parameter
- PINN architecture: hidden dim, num layers

Results are saved as a structured JSON/CSV for paper tables.

Usage:
    python scripts/run_ablations.py
"""

from __future__ import annotations


def main() -> None:
    """Run all ablation experiments."""
    # TODO: Implement ablation runner:
    #   1. Define ablation grid (dict of param_name -> list of values)
    #   2. For each ablation configuration:
    #       a. Modify base config
    #       b. Run pipeline (or relevant subset)
    #       c. Collect metrics: discovered_equation, R2, rel_l2, complexity
    #   3. Save results to outputs/ablations/results.csv
    #   4. Print summary table
    pass


if __name__ == "__main__":
    main()
