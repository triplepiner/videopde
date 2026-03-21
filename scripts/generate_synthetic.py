"""Generate synthetic Navier-Stokes data for benchmarking.

Runs the spectral NS solver (2D or 3D), advects a passive tracer (2D only),
renders multi-view image sequences, and saves ground-truth fields.

Usage:
    python scripts/generate_synthetic.py                              # 2D Re=100 default
    python scripts/generate_synthetic.py --re 500                     # single Re
    python scripts/generate_synthetic.py --all                        # Re={100,500,1000}
    python scripts/generate_synthetic.py --spatial-dim 3              # 3D Re=100
    python scripts/generate_synthetic.py --spatial-dim 3 --n-grid 64  # 3D, 64³
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro

from videopde.utils.solver_factory import get_solver
from videopde.utils.synthetic_renderer import (
    SpectralTracerSolver,
    SyntheticRenderer,
    save_ground_truth,
)


@dataclass
class Args:
    """Synthetic data generation parameters."""

    re: float = 100.0
    """Reynolds number."""

    n_grid: int = 0
    """Spatial grid resolution. 0 = auto (128 for 2D, 64 for 3D)."""

    spatial_dim: int = 2
    """Spatial dimensionality (2 or 3)."""

    t_final: float = 10.0
    """Simulation end time."""

    n_snapshots: int = 50
    """Number of evenly-spaced snapshots (including t=0)."""

    output_dir: str = "data/synthetic"
    """Base output directory."""

    all: bool = False
    """Generate for Re = {100, 500, 1000}."""

    render_images: bool = True
    """Render multi-view PNG image sequences (2D only)."""

    seed: int = 42
    """Random seed for noise generation."""


def generate_one_2d(
    Re: float,
    n_grid: int,
    t_final: float,
    n_snapshots: int,
    output_base: str,
    render_images: bool = True,
    seed: int = 42,
) -> None:
    """Generate 2D synthetic data for a single Reynolds number."""
    from videopde.utils.ns_solver import SpectralNSSolver

    re_str = f"re{int(Re)}" if Re == int(Re) else f"re{Re}"
    output_dir = Path(output_base) / re_str

    print(f"\n{'='*60}")
    print(f"  Generating 2D: Re={Re}, N={n_grid}, T_final={t_final}, snapshots={n_snapshots}")
    print(f"  Output: {output_dir}")
    print(f"{'='*60}")

    # --- Stage 1: Solve Navier-Stokes ---
    print("\n[1/4] Solving 2D Navier-Stokes (spectral, RK4)...")
    solver = SpectralNSSolver(Re=Re, N=n_grid)
    ic = solver.multimode_vorticity()
    result = solver.solve(T_final=t_final, N_snapshots=n_snapshots,
                          initial_condition=ic, verbose=True)

    vel_comps = result["velocity_components"]
    u, v = vel_comps[0], vel_comps[1]
    omega = result["omega"]
    diag = result["diagnostics"]

    # --- Stage 2: Verify divergence-free ---
    print("\n[2/4] Verifying divergence-free condition...")
    max_div_start = solver.max_divergence(u[:, :, 0], v[:, :, 0])
    max_div_end = solver.max_divergence(u[:, :, -1], v[:, :, -1])
    print(f"  max|div(u)| at t=0:     {max_div_start:.2e}")
    print(f"  max|div(u)| at t=T:     {max_div_end:.2e}")

    # --- Stage 3: Advect passive tracer ---
    print("\n[3/4] Advecting passive tracer (κ=0.001)...")
    tracer_solver = SpectralTracerSolver(N=n_grid, domain_size=solver.L)
    tracer = tracer_solver.solve(u, v, result["time"])

    # --- Stage 4: Save and render ---
    print("\n[4/4] Saving ground truth...")
    gt_path = save_ground_truth(output_dir, result, tracer=tracer, Re=Re, domain_size=solver.L)
    print(f"  Saved: {gt_path}")

    if render_images:
        print("  Rendering multi-view images...")
        renderer = SyntheticRenderer(seed=seed)
        renderer.render_and_save(output_dir, u, v, omega, tracer=tracer)
        print(f"  Rendered {n_snapshots} frames × {renderer.n_cameras} cameras")

    # --- Summary ---
    vel_mag_start = np.sqrt(u[:, :, 0] ** 2 + v[:, :, 0] ** 2)
    vel_mag_end = np.sqrt(u[:, :, -1] ** 2 + v[:, :, -1] ** 2)

    print(f"\n  Summary for Re={Re}:")
    print(f"    Grid:             {n_grid}×{n_grid}")
    print(f"    Total RK4 steps:  {diag['total_steps']}")
    print(f"    Max |u| (start):  {vel_mag_start.max():.6f}")
    print(f"    Max |u| (end):    {vel_mag_end.max():.6f}")
    print(f"    Mean CFL:         {diag['cfl_history'].mean():.4f}")
    print(f"    Max CFL:          {diag['cfl_history'].max():.4f}")
    print(f"    Energy (start):   {diag['energy'][0]:.6f}")
    print(f"    Energy (end):     {diag['energy'][-1]:.6f}")
    print(f"    Energy ratio:     {diag['energy'][-1] / diag['energy'][0]:.4f}")


def generate_one_3d(
    Re: float,
    n_grid: int,
    t_final: float,
    n_snapshots: int,
    output_base: str,
    seed: int = 42,
) -> None:
    """Generate 3D synthetic data for a single Reynolds number."""
    from videopde.utils.ns_solver_3d import SpectralNSSolver3D

    re_str = f"re{int(Re)}" if Re == int(Re) else f"re{Re}"
    output_dir = Path(output_base) / f"3d_{re_str}"

    print(f"\n{'='*60}")
    print(f"  Generating 3D: Re={Re}, N={n_grid}³, T_final={t_final}, snapshots={n_snapshots}")
    print(f"  Output: {output_dir}")
    print(f"  Grid points: {n_grid**3:,}")
    print(f"{'='*60}")

    # --- Stage 1: Solve 3D Navier-Stokes ---
    print("\n[1/3] Solving 3D Navier-Stokes (spectral, RK4, Leray projection)...")
    solver = SpectralNSSolver3D(Re=Re, N=n_grid)
    ic = solver.multimode_3d()
    result = solver.solve(T_final=t_final, N_snapshots=n_snapshots,
                          initial_condition=ic, verbose=True)

    vel_comps = result["velocity_components"]
    u, v, w = vel_comps[0], vel_comps[1], vel_comps[2]
    diag = result["diagnostics"]

    # --- Stage 2: Verify divergence-free ---
    print("\n[2/3] Verifying divergence-free condition...")
    max_div_start = solver.max_divergence(u[:, :, :, 0], v[:, :, :, 0], w[:, :, :, 0])
    max_div_end = solver.max_divergence(u[:, :, :, -1], v[:, :, :, -1], w[:, :, :, -1])
    print(f"  max|div(u)| at t=0:     {max_div_start:.2e}")
    print(f"  max|div(u)| at t=T:     {max_div_end:.2e}")

    # --- Stage 3: Save ---
    print("\n[3/3] Saving ground truth...")
    gt_path = save_ground_truth(output_dir, result, Re=Re, domain_size=solver.L)
    print(f"  Saved: {gt_path}")

    # --- Summary ---
    vel_mag_start = np.sqrt(u[:, :, :, 0] ** 2 + v[:, :, :, 0] ** 2 + w[:, :, :, 0] ** 2)
    vel_mag_end = np.sqrt(u[:, :, :, -1] ** 2 + v[:, :, :, -1] ** 2 + w[:, :, :, -1] ** 2)

    print(f"\n  Summary for 3D Re={Re}:")
    print(f"    Grid:             {n_grid}³ ({n_grid**3:,} points)")
    print(f"    Total RK4 steps:  {diag['total_steps']}")
    print(f"    Max |u| (start):  {vel_mag_start.max():.6f}")
    print(f"    Max |u| (end):    {vel_mag_end.max():.6f}")
    print(f"    Mean CFL:         {diag['cfl_history'].mean():.4f}")
    print(f"    Max CFL:          {diag['cfl_history'].max():.4f}")
    print(f"    Energy (start):   {diag['energy'][0]:.6f}")
    print(f"    Energy (end):     {diag['energy'][-1]:.6f}")
    print(f"    Energy ratio:     {diag['energy'][-1] / diag['energy'][0]:.4f}")


def main() -> None:
    """Entry point: parse CLI args and generate data."""
    args = tyro.cli(Args)

    # Auto-select grid resolution
    n_grid = args.n_grid
    if n_grid == 0:
        n_grid = 64 if args.spatial_dim == 3 else 128

    re_list = [100.0, 500.0, 1000.0] if args.all else [args.re]

    for re in re_list:
        if args.spatial_dim == 3:
            generate_one_3d(
                Re=re,
                n_grid=n_grid,
                t_final=args.t_final,
                n_snapshots=args.n_snapshots,
                output_base=args.output_dir,
                seed=args.seed,
            )
        else:
            generate_one_2d(
                Re=re,
                n_grid=n_grid,
                t_final=args.t_final,
                n_snapshots=args.n_snapshots,
                output_base=args.output_dir,
                render_images=args.render_images,
                seed=args.seed,
            )

    print("\nDone.")


if __name__ == "__main__":
    main()
