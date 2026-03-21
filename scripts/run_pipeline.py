#!/usr/bin/env python
"""Run the full VideoPDE pipeline.

Executes all stages sequentially: data loading → reconstruction →
velocity extraction → denoising → SINDy discovery → PINN validation →
reporting.  Each stage is independently timed and error-fenced.

Usage:
    python scripts/run_pipeline.py --config configs/synthetic_re100.yaml
    python scripts/run_pipeline.py --config configs/oracle.yaml --oracle
    python scripts/run_pipeline.py --config configs/default.yaml --skip-reconstruction --no-denoising
    python scripts/run_pipeline.py --config configs/default.yaml --noise-level 0.1
"""

from __future__ import annotations

import json
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# ======================================================================
# CLI args
# ======================================================================


@dataclass
class PipelineArgs:
    """Command-line arguments for the VideoPDE pipeline."""

    config: str = "configs/default.yaml"
    """Path to YAML configuration file."""

    oracle: bool = False
    """Use ground-truth velocity (skip reconstruction + extraction)."""

    skip_reconstruction: bool = False
    """Skip Stage 2 (4DGS reconstruction). Uses GT positions instead."""

    simulate_reconstruction: bool = False
    """Generate noisy dummy Gaussian trajectories from GT (for testing)."""

    no_denoising: bool = False
    """Skip denoising stage (ablation: raw field → SINDy)."""

    gaussian_blur: bool = False
    """Use Gaussian smoothing instead of physics-aware denoiser."""

    gaussian_blur_sigma: float = 1.0
    """Sigma for Gaussian blur baseline (in grid cells)."""

    noise_level: float = 0.0
    """Add this much noise (fraction of std) to extracted field before denoising."""

    skip_validation: bool = False
    """Skip PINN validation stage."""

    sindy_method: str = "stlsq"
    """SINDy method: 'stlsq', 'weak', or 'ensemble'."""

    vorticity_form: bool = True
    """Use vorticity-form SINDy (recommended for NS)."""

    device: str = ""
    """Override device from config ('cpu', 'cuda')."""

    seed: int = 0
    """Override random seed (0 = use config value)."""

    quiet: bool = False
    """Suppress per-stage banners."""


# ======================================================================
# Timer / banner helpers
# ======================================================================


class StageTimer:
    """Context manager that times a pipeline stage."""

    def __init__(self, name: str, quiet: bool = False):
        self.name = name
        self.quiet = quiet
        self.elapsed = 0.0

    def __enter__(self):
        if not self.quiet:
            print(f"\n{'='*60}")
            print(f"  {self.name}")
            print(f"{'='*60}")
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.t0
        if not self.quiet:
            print(f"  [{self.name}] done in {self.elapsed:.1f}s")
        return False


# ======================================================================
# Individual stages
# ======================================================================


def stage_load_data(args: PipelineArgs, cfg):
    """STAGE 1: Load config and data."""
    from videopde.utils.synthetic_renderer import load_ground_truth

    # Find data directory — 3D data uses '3d_re{Re}' prefix
    data_dir = Path(cfg.data.data_dir)
    re_int = int(cfg.data.reynolds_number)
    if cfg.data.spatial_dim == 3:
        re_str = f"3d_re{re_int}"
    else:
        re_str = f"re{re_int}"
    gt_path = data_dir / re_str / "ground_truth.npz"

    if not gt_path.exists():
        dim_flag = f" --spatial-dim {cfg.data.spatial_dim}" if cfg.data.spatial_dim == 3 else ""
        raise FileNotFoundError(
            f"Ground truth not found: {gt_path}\n"
            f"Run: python scripts/generate_synthetic.py --re {re_int}{dim_flag}"
        )

    data = load_ground_truth(gt_path)

    vel_comps = data["velocity_components"]
    u = vel_comps[0]
    grid_str = "x".join(str(s) for s in u.shape[:-1])
    print(f"  Grid:       {grid_str}")
    print(f"  Timesteps:  {u.shape[-1]}")
    print(f"  Re:         {data['Re']:.0f}")
    print(f"  nu:         {data['nu']:.6f}")
    print(f"  Domain:     {data['domain_size']:.4f}")
    energy = 0.5 * np.mean(sum(vc**2 for vc in vel_comps))
    print(f"  Mean KE:    {energy:.6f}")

    return data


def stage_extraction(args: PipelineArgs, cfg, data: dict):
    """STAGE 3: Velocity extraction (oracle or from trajectories)."""
    vel_comps = data["velocity_components"]  # list of (*spatial, T) arrays

    if args.oracle or args.skip_reconstruction:
        # Oracle mode: use GT directly, stack to (*spatial, T, D)
        velocity = np.stack(vel_comps, axis=-1)
        print(f"  Oracle mode: using ground-truth velocity {velocity.shape}")
    else:
        raise NotImplementedError(
            "4DGS reconstruction is not yet implemented for 2D+T experiments.\n"
            "Use --oracle or --skip-reconstruction to bypass."
        )

    # Optionally add noise
    if args.noise_level > 0:
        rng = np.random.default_rng(cfg.seed)
        std = float(np.std(velocity))
        noise = rng.normal(0, args.noise_level * std, size=velocity.shape)
        velocity = velocity + noise
        print(f"  Added {args.noise_level*100:.0f}% noise (std={args.noise_level*std:.6f})")

    return velocity


def stage_denoising(args: PipelineArgs, cfg, velocity: np.ndarray, clean_velocity: np.ndarray):
    """STAGE 4: Denoising."""
    if args.no_denoising or (args.oracle and args.noise_level == 0.0):
        reason = "--no-denoising" if args.no_denoising else "oracle mode (clean data)"
        print(f"  Skipped ({reason})")
        return velocity

    if args.gaussian_blur:
        from scipy.ndimage import gaussian_filter
        sigma = args.gaussian_blur_sigma
        denoised = np.zeros_like(velocity)
        T = velocity.shape[-2]
        D = velocity.shape[-1]
        spatial_dim = cfg.data.spatial_dim
        for t_idx in range(T):
            for d_idx in range(D):
                # Build index for (*spatial, t_idx, d_idx)
                slc = tuple([slice(None)] * spatial_dim) + (t_idx, d_idx)
                denoised[slc] = gaussian_filter(velocity[slc], sigma=sigma)
        print(f"  Gaussian blur (sigma={sigma})")
        return denoised

    # Physics-aware denoiser
    from videopde.config import PipelineConfig
    from videopde.denoiser import DenoiserTrainer

    device = args.device or cfg.device
    trainer = DenoiserTrainer(cfg, model_type="unet", device=device)
    print(f"  Training physics-aware denoiser ({cfg.denoiser.num_epochs} epochs)...")
    trainer.train(clean_velocity)
    denoised = trainer.denoise(velocity)
    print(f"  Denoised: MSE={np.mean((denoised - clean_velocity)**2):.8f}")
    return denoised


def stage_discovery(args: PipelineArgs, cfg, velocity: np.ndarray, data: dict):
    """STAGE 5: SINDy equation discovery."""
    from videopde.discovery import (
        CandidateLibrary,
        SINDyDiscoverer,
        SymbolicOutput,
        get_vorticity_ns_ground_truth,
        subsample_data,
    )

    Re = data["Re"]
    nu = data["nu"]
    domain_size = data["domain_size"]
    N = velocity.shape[0]
    T = velocity.shape[-2]
    dt_data = float(data["time"][1] - data["time"][0])
    dx = domain_size / N

    dc = cfg.discovery

    lib = CandidateLibrary(
        poly_degree=dc.library_order,
        deriv_order=dc.derivative_order,
        include_advection=dc.include_nonlinear,
        spatial_dim=cfg.data.spatial_dim,
    )

    vel_dict = {"velocity": velocity, "dt": dt_data}
    if "omega" in data:
        # Transpose omega from (N, N, T) to match velocity's inner T dim
        vel_dict["omega"] = data["omega"]

    spatial_dim = cfg.data.spatial_dim
    spacings = tuple(dx for _ in range(spatial_dim))

    if args.vorticity_form:
        print("  Building vorticity-form library...")
        theta, domegadt, feature_names = lib.build_vorticity(
            vel_dict, spacings
        )
        target = domegadt  # (M, 1) for 2D, (M, 3) for 3D
        if spatial_dim == 2:
            component_names = ["omega"]
        else:
            component_names = ["omega_x", "omega_y", "omega_z"]
    else:
        print("  Building velocity-form library...")
        theta, dudt, feature_names = lib.build(vel_dict, spacings)
        target = dudt  # (M, D)
        component_names = ["u", "v", "w"][:spatial_dim]

    print(f"  Library: {theta.shape[0]} samples, {theta.shape[1]} terms")
    print(f"  Features: {feature_names}")

    # Subsample
    theta_sub, target_sub = subsample_data(
        theta, target, dc.num_subsamples, seed=cfg.seed
    )
    print(f"  Subsampled: {theta_sub.shape[0]} points")

    # Discover
    discoverer = SINDyDiscoverer(
        threshold=dc.threshold,
        max_iter=dc.max_iter,
        alpha=dc.alpha,
        normalize=dc.normalize_columns,
    )

    equations = []
    D_target = target_sub.shape[1] if target_sub.ndim > 1 else 1

    for d_idx in range(D_target):
        rhs = target_sub[:, d_idx] if target_sub.ndim > 1 else target_sub.ravel()
        cname = component_names[d_idx] if d_idx < len(component_names) else f"c{d_idx}"

        if args.sindy_method == "stlsq":
            eq = discoverer.discover_stlsq(theta_sub, rhs, feature_names, cname)
        elif args.sindy_method == "ensemble":
            eq = discoverer.discover_ensemble(theta_sub, rhs, feature_names, cname)
        elif args.sindy_method == "weak":
            eq = discoverer.discover_weak_sindy(
                velocity, spacings, dt_data, feature_names,
                component_idx=d_idx, component_name=cname,
            )
        else:
            raise ValueError(f"Unknown SINDy method: {args.sindy_method}")

        equations.append(eq)

    # Display results
    sym = SymbolicOutput(equations, spatial_dim=cfg.data.spatial_dim)
    print(f"\n  {'*'*50}")
    print(f"  DISCOVERED EQUATIONS ({args.sindy_method}):")
    print(f"  {'*'*50}")
    for eq in equations:
        print(f"    {eq.to_symbolic()}")
        if eq.r_squared is not None:
            print(f"    R² = {eq.r_squared:.6f}")

    # Ground truth comparison
    gt_terms = None
    if args.vorticity_form:
        gt_terms_dict, gt_coeffs = get_vorticity_ns_ground_truth(
            cfg.data.spatial_dim, Re, feature_names
        )
        gt_terms = gt_terms_dict
        print(f"\n{sym.compare_report(gt_terms)}")

        for eq in equations:
            cname = eq.component_name
            gt_key = f"d{cname}/dt"
            if gt_key in gt_terms:
                metrics = eq.compare_to_ground_truth(gt_terms[gt_key])
                print(f"\n  Structure: P={metrics['precision']:.2f} "
                      f"R={metrics['recall']:.2f} F1={metrics['f1']:.2f}")

    # PDE identification
    pde_id = sym.identify_known_pde()
    if pde_id:
        print(f"\n  Identified as: {pde_id}")

    return equations, feature_names, gt_terms, sym


def stage_validation(args: PipelineArgs, cfg, equations, data: dict):
    """STAGE 6: PINN validation."""
    from videopde.validation.compare import PipelineValidator

    vel_comps = data["velocity_components"]
    velocity = np.stack(vel_comps, axis=-1)  # (*spatial, T, D)
    domain_size = data["domain_size"]
    N = velocity.shape[0]
    dt_data = float(data["time"][1] - data["time"][0])
    dx = domain_size / N

    device = args.device or cfg.device

    validator = PipelineValidator(
        config=cfg.validation,
        equations=equations,
        spatial_dim=cfg.data.spatial_dim,
        holdout_fraction=0.2,
        device=device,
    )

    spatial_dim = cfg.data.spatial_dim
    spacings = tuple(dx for _ in range(spatial_dim))

    report = validator.validate(
        velocity_field=velocity,
        grid_spacings=spacings,
        dt=dt_data,
    )

    print(f"\n  Validation results:")
    print(f"    Relative L2: {report['relative_l2']:.6f}")
    print(f"    PSNR:        {report['psnr']:.2f} dB")
    print(f"    Correlation: {report['correlation']:.6f}")

    return report


def stage_reporting(args, cfg, timings, results, output_dir):
    """STAGE 7: Save results and print summary."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save config
    from videopde.config import save_config
    save_config(cfg, output_dir / "config.yaml")

    # Save timing
    with open(output_dir / "timing.json", "w") as f:
        json.dump(timings, f, indent=2)

    # Save results
    for key, val in results.items():
        path = output_dir / f"{key}.json"
        if isinstance(val, dict):
            with open(path, "w") as f:
                json.dump(val, f, indent=2, default=str)

    # Save discovered equations
    if "equations" in results:
        eqs = results["equations"]
        eq_data = []
        for eq in eqs:
            eq_data.append({
                "component": eq.component_name,
                "method": eq.method,
                "r_squared": eq.r_squared,
                "symbolic": eq.to_symbolic(),
                "active_terms": eq.active_terms,
                "coefficients": {
                    eq.feature_names[i]: float(eq.coefficients[i])
                    for i in eq.active_terms
                },
            })
        with open(output_dir / "discovered_equations.json", "w") as f:
            json.dump(eq_data, f, indent=2)

    # Print summary table
    print(f"\n{'='*60}")
    print(f"  PIPELINE SUMMARY")
    print(f"{'='*60}")
    print(f"  Experiment: {cfg.experiment_name}")
    print(f"  Output:     {output_dir}")
    print(f"\n  Timing:")
    total_time = 0.0
    for stage, t in timings.items():
        print(f"    {stage:<25s} {t:>8.1f}s")
        total_time += t
    print(f"    {'TOTAL':<25s} {total_time:>8.1f}s")

    if "equations" in results:
        print(f"\n  Discovered equations:")
        for eq in results["equations"]:
            print(f"    {eq.to_symbolic()}")

    if "validation_report" in results and results["validation_report"]:
        vr = results["validation_report"]
        print(f"\n  Validation:")
        print(f"    Relative L2: {vr.get('relative_l2', 'N/A')}")
        print(f"    Correlation: {vr.get('correlation', 'N/A')}")


# ======================================================================
# Main
# ======================================================================


def main() -> None:
    """Run the full VideoPDE pipeline."""
    import tyro
    from videopde.config import load_config

    args = tyro.cli(PipelineArgs)
    cfg = load_config(args.config)

    # Overrides
    if args.device:
        cfg.device = args.device
    if args.seed:
        cfg.seed = args.seed

    # Set seeds
    np.random.seed(cfg.seed)
    try:
        import torch
        torch.manual_seed(cfg.seed)
    except ImportError:
        pass

    output_dir = Path(cfg.output_dir) / cfg.experiment_name
    timings: dict[str, float] = {}
    results: dict = {}

    print(f"VideoPDE Pipeline — {cfg.experiment_name}")
    print(f"  Config: {args.config}")
    print(f"  Spatial: {cfg.data.spatial_dim}D")
    print(f"  Device: {cfg.device}")
    print(f"  Seed:   {cfg.seed}")

    # --- STAGE 1: Data Loading ---
    data = None
    with StageTimer("Stage 1: Data Loading", args.quiet) as st:
        try:
            data = stage_load_data(args, cfg)
        except Exception:
            traceback.print_exc()
            print("  FAILED — cannot continue without data")
            return
    timings["data_loading"] = st.elapsed

    # --- STAGE 2: Reconstruction ---
    with StageTimer("Stage 2: Reconstruction", args.quiet) as st:
        if args.oracle or args.skip_reconstruction:
            print("  Skipped (oracle/skip-reconstruction mode)")
        elif args.simulate_reconstruction:
            print("  Simulating reconstruction artifacts (not implemented yet)")
        else:
            print("  4DGS reconstruction not implemented — use --oracle or --skip-reconstruction")
    timings["reconstruction"] = st.elapsed

    # --- STAGE 3: Velocity Extraction ---
    velocity = None
    with StageTimer("Stage 3: Velocity Extraction", args.quiet) as st:
        try:
            velocity = stage_extraction(args, cfg, data)
            # Save extracted field
            out_path = output_dir / "extracted_velocity.npz"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_path, velocity=velocity)
        except Exception:
            traceback.print_exc()
            print("  FAILED")
    timings["extraction"] = st.elapsed

    if velocity is None:
        print("Cannot continue without velocity field.")
        return

    # --- STAGE 4: Denoising ---
    clean_velocity = np.stack(data["velocity_components"], axis=-1)
    with StageTimer("Stage 4: Denoising", args.quiet) as st:
        try:
            velocity = stage_denoising(args, cfg, velocity, clean_velocity)
            out_path = output_dir / "denoised_velocity.npz"
            np.savez_compressed(out_path, velocity=velocity)
        except Exception:
            traceback.print_exc()
            print("  FAILED — continuing with raw field")
    timings["denoising"] = st.elapsed

    # --- STAGE 5: Equation Discovery ---
    equations = None
    with StageTimer("Stage 5: Equation Discovery", args.quiet) as st:
        try:
            equations, feature_names, gt_terms, sym = stage_discovery(
                args, cfg, velocity, data
            )
            results["equations"] = equations
            results["feature_names"] = feature_names
        except Exception:
            traceback.print_exc()
            print("  FAILED")
    timings["discovery"] = st.elapsed

    # --- STAGE 6: PINN Validation ---
    validation_report = None
    with StageTimer("Stage 6: PINN Validation", args.quiet) as st:
        if args.skip_validation:
            print("  Skipped (--skip-validation)")
        elif equations is None:
            print("  Skipped — no discovered equations")
        else:
            try:
                validation_report = stage_validation(args, cfg, equations, data)
                results["validation_report"] = validation_report
            except Exception:
                traceback.print_exc()
                print("  FAILED")
    timings["validation"] = st.elapsed

    # --- STAGE 7: Reporting ---
    with StageTimer("Stage 7: Reporting", args.quiet) as st:
        try:
            stage_reporting(args, cfg, timings, results, output_dir)
        except Exception:
            traceback.print_exc()
    timings["reporting"] = st.elapsed


if __name__ == "__main__":
    main()
