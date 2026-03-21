#!/usr/bin/env python
"""Run ablation experiments for VideoPDE.

Systematically evaluates: denoising methods, grid resolution, noise
sensitivity, Reynolds number, SINDy variants, and 3D discovery.

Usage:
    python scripts/run_ablations.py --ablation all
    python scripts/run_ablations.py --ablation noise
    python scripts/run_ablations.py --ablation denoising,reynolds
    python scripts/run_ablations.py --ablation 3d_discovery
"""

from __future__ import annotations

import json
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class AblationArgs:
    """Command-line arguments for ablation runner."""

    ablation: str = "all"
    """Which ablations to run: 'all' or comma-separated list of
    {denoising, resolution, noise, reynolds, sindy, 3d_discovery}."""

    data_dir: str = "data/synthetic"
    """Path to synthetic data directory."""

    output_dir: str = "results/ablations"
    """Output directory for results."""

    device: str = "cpu"
    """Compute device."""

    seed: int = 42
    """Random seed."""


# ======================================================================
# Helpers
# ======================================================================


def load_gt_data(data_dir: str, Re: int, spatial_dim: int = 2) -> dict:
    """Load ground truth data for a given Reynolds number and dimensionality."""
    from videopde.utils.synthetic_renderer import load_ground_truth

    if spatial_dim == 3:
        path = Path(data_dir) / f"3d_re{Re}" / "ground_truth.npz"
    else:
        path = Path(data_dir) / f"re{Re}" / "ground_truth.npz"
    if not path.exists():
        raise FileNotFoundError(f"Data not found: {path}")
    return load_ground_truth(path)


def run_sindy_discovery(
    velocity: np.ndarray,
    data: dict,
    spatial_dim: int = 2,
    method: str = "stlsq",
    threshold: float = 0.005,
    alpha: float = 1e-6,
    normalize: bool = False,
    num_subsamples: int = 10000,
    seed: int = 42,
) -> dict:
    """Run SINDy discovery and return metrics.

    Works for both 2D (scalar vorticity) and 3D (vector vorticity).
    For 3D, runs 3 regressions and aggregates metrics.

    Args:
        velocity: (*spatial, T, D) velocity field.
        data: Ground truth data dict (from load_ground_truth).
        spatial_dim: 2 or 3.
        method: 'stlsq', 'ensemble', or 'weak'.
        threshold: STLSQ threshold.
        alpha: Ridge alpha.
        normalize: Normalize columns.
        num_subsamples: Number of subsamples.
        seed: Random seed.

    Returns:
        Dict with metrics. For 3D, metrics are averaged over components.
    """
    from videopde.discovery import (
        CandidateLibrary,
        SINDyDiscoverer,
        get_vorticity_ns_ground_truth,
        subsample_data,
    )

    Re = data["Re"]
    domain_size = data["domain_size"]
    N = velocity.shape[0]
    dt = float(data["time"][1] - data["time"][0])
    dx = domain_size / N
    spacings = tuple(dx for _ in range(spatial_dim))

    lib = CandidateLibrary(
        poly_degree=2, deriv_order=2, include_advection=True,
        spatial_dim=spatial_dim,
    )
    vel_dict = {"velocity": velocity, "dt": dt}
    if "omega" in data:
        vel_dict["omega"] = data["omega"]

    theta, domegadt, feature_names = lib.build_vorticity(vel_dict, spacings)
    theta_sub, target_sub = subsample_data(theta, domegadt, num_subsamples, seed=seed)

    discoverer = SINDyDiscoverer(
        threshold=threshold, max_iter=50, alpha=alpha, normalize=normalize,
    )

    gt_terms_dict, _ = get_vorticity_ns_ground_truth(spatial_dim, Re, feature_names)

    D_target = target_sub.shape[1] if target_sub.ndim > 1 else 1
    if spatial_dim == 2:
        component_names = ["omega"]
    else:
        component_names = ["omega_x", "omega_y", "omega_z"]

    all_equations = []
    all_metrics = []
    for d_idx in range(D_target):
        rhs = target_sub[:, d_idx] if target_sub.ndim > 1 else target_sub.ravel()
        cname = component_names[d_idx]

        if method == "stlsq":
            eq = discoverer.discover_stlsq(theta_sub, rhs, feature_names, cname)
        elif method == "ensemble":
            eq = discoverer.discover_ensemble(theta_sub, rhs, feature_names, cname, seed=seed)
        elif method == "weak":
            eq = discoverer.discover_weak_sindy(
                velocity, spacings, dt, feature_names,
                component_idx=d_idx, component_name=cname,
            )
        else:
            raise ValueError(f"Unknown method: {method}")

        gt_key = f"d{cname}/dt"
        gt = gt_terms_dict.get(gt_key, {})
        metrics = eq.compare_to_ground_truth(gt)
        all_equations.append(eq)
        all_metrics.append(metrics)

    # Aggregate: average across components
    avg_f1 = np.mean([m["f1"] for m in all_metrics])
    avg_prec = np.mean([m["precision"] for m in all_metrics])
    avg_rec = np.mean([m["recall"] for m in all_metrics])
    total_spurious = sum(len(m["false_positives"]) for m in all_metrics)
    max_err = 0.0
    for m in all_metrics:
        if m["per_term_error"]:
            max_err = max(max_err, max(m["per_term_error"].values()))
    avg_r2 = np.mean([eq.r_squared for eq in all_equations if eq.r_squared is not None])

    equations_str = " | ".join(eq.to_symbolic() for eq in all_equations)
    all_coeffs = {}
    for eq in all_equations:
        for i in eq.active_terms:
            all_coeffs[f"{eq.component_name}:{eq.feature_names[i]}"] = float(eq.coefficients[i])

    return {
        "f1": float(avg_f1),
        "precision": float(avg_prec),
        "recall": float(avg_rec),
        "n_active": sum(len(eq.active_terms) for eq in all_equations),
        "n_spurious": total_spurious,
        "max_coeff_error": float(max_err),
        "r_squared": float(avg_r2),
        "equation": equations_str,
        "coefficients": all_coeffs,
        "n_equations": D_target,
    }


def print_table(title: str, rows: list[dict], key_col: str, metric_cols: list[str]):
    """Print a formatted comparison table."""
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")

    # Header
    header = f"  {key_col:<20s}"
    for col in metric_cols:
        header += f" {col:>12s}"
    print(header)
    print("  " + "-" * (20 + 13 * len(metric_cols)))

    # Rows
    for row in rows:
        line = f"  {str(row[key_col]):<20s}"
        for col in metric_cols:
            val = row.get(col, "N/A")
            if isinstance(val, float):
                line += f" {val:>12.4f}"
            else:
                line += f" {str(val):>12s}"
        print(line)


# ======================================================================
# Ablation experiments
# ======================================================================


def ablation_denoising(args: AblationArgs) -> list[dict]:
    """ABLATION A: Denoising method comparison."""
    print("\n" + "#" * 60)
    print("  ABLATION A: Denoising Methods (Re=100, 10% noise)")
    print("#" * 60)

    data = load_gt_data(args.data_dir, 100)
    vel_comps = data["velocity_components"]
    clean = np.stack(vel_comps, axis=-1)

    # Add 10% noise
    rng = np.random.default_rng(args.seed)
    std = float(np.std(clean))
    noisy = clean + rng.normal(0, 0.1 * std, size=clean.shape)

    results = []

    # 1. No denoising
    print("\n  [1/3] No denoising (raw noisy field)...")
    r = run_sindy_discovery(noisy, data, seed=args.seed)
    r["method"] = "None"
    results.append(r)
    print(f"    F1={r['f1']:.2f}, spurious={r['n_spurious']}")

    # 2. Gaussian blur
    print("  [2/3] Gaussian blur (sigma=1.0)...")
    from scipy.ndimage import gaussian_filter
    blurred = np.zeros_like(noisy)
    T = noisy.shape[-2]
    D = noisy.shape[-1]
    for t in range(T):
        for d in range(D):
            slc = tuple([slice(None)] * 2) + (t, d)
            blurred[slc] = gaussian_filter(noisy[slc], sigma=1.0)
    r = run_sindy_discovery(blurred, data, seed=args.seed)
    r["method"] = "Gaussian blur"
    results.append(r)
    print(f"    F1={r['f1']:.2f}, spurious={r['n_spurious']}")

    # 3. Physics-aware denoiser
    print("  [3/3] Physics-aware denoiser...")
    try:
        from videopde.config import load_config
        from videopde.denoiser import DenoiserTrainer

        cfg = load_config("configs/default.yaml")
        cfg.device = args.device
        cfg.denoiser.num_epochs = 30  # quick for ablation
        trainer = DenoiserTrainer(cfg, device=args.device)
        trainer.train(clean)
        denoised = trainer.denoise(noisy)
        r = run_sindy_discovery(denoised, data, seed=args.seed)
        r["method"] = "Physics denoiser"
        results.append(r)
        print(f"    F1={r['f1']:.2f}, spurious={r['n_spurious']}")
    except Exception:
        traceback.print_exc()
        print("    FAILED — skipping physics denoiser")

    print_table(
        "Denoising Ablation",
        results, "method",
        ["f1", "precision", "recall", "n_spurious", "max_coeff_error"],
    )
    return results


def ablation_resolution(args: AblationArgs) -> list[dict]:
    """ABLATION B: Grid resolution sweep."""
    print("\n" + "#" * 60)
    print("  ABLATION B: Grid Resolution (Re=100, oracle, STLSQ)")
    print("#" * 60)

    data = load_gt_data(args.data_dir, 100)
    vel_comps = data["velocity_components"]
    u = vel_comps[0]
    N_full = u.shape[0]

    resolutions = [16, 32, 64]
    if N_full >= 128:
        resolutions.append(128)

    results = []
    for res in resolutions:
        print(f"\n  Resolution: {res}x{res}...")
        step = max(1, N_full // res)
        ds_comps = [vc[::step, ::step, :] for vc in vel_comps]
        data_ds = dict(data)
        data_ds["velocity_components"] = ds_comps
        data_ds["coordinates"] = [c[::step] for c in data["coordinates"]]
        if "omega" in data:
            data_ds["omega"] = data["omega"][::step, ::step, :]

        vel = np.stack(ds_comps, axis=-1)
        r = run_sindy_discovery(vel, data_ds, seed=args.seed)
        r["resolution"] = f"{res}x{res}"
        results.append(r)
        print(f"    F1={r['f1']:.2f}, R²={r['r_squared']:.4f}")

    print_table(
        "Resolution Ablation",
        results, "resolution",
        ["f1", "r_squared", "n_active", "max_coeff_error"],
    )
    return results


def ablation_noise(args: AblationArgs) -> list[dict]:
    """ABLATION C: Noise level sweep."""
    print("\n" + "#" * 60)
    print("  ABLATION C: Noise Sensitivity (Re=100, STLSQ)")
    print("#" * 60)

    data = load_gt_data(args.data_dir, 100)
    vel_comps = data["velocity_components"]
    clean = np.stack(vel_comps, axis=-1)
    std = float(np.std(clean))

    noise_levels = [0.0, 0.01, 0.05, 0.10, 0.20, 0.50]
    results = []

    for nl in noise_levels:
        print(f"\n  Noise: {nl*100:.0f}%...")
        rng = np.random.default_rng(args.seed)
        if nl > 0:
            noisy = clean + rng.normal(0, nl * std, size=clean.shape)
        else:
            noisy = clean.copy()

        r = run_sindy_discovery(noisy, data, seed=args.seed)
        r["noise_pct"] = f"{nl*100:.0f}%"
        r["noise_level"] = nl
        results.append(r)
        print(f"    F1={r['f1']:.2f}, R²={r['r_squared']:.4f}, spurious={r['n_spurious']}")

    print_table(
        "Noise Sensitivity",
        results, "noise_pct",
        ["f1", "precision", "recall", "n_spurious", "max_coeff_error"],
    )
    return results


def ablation_reynolds(args: AblationArgs) -> list[dict]:
    """ABLATION D: Reynolds number sweep."""
    print("\n" + "#" * 60)
    print("  ABLATION D: Reynolds Number (oracle, STLSQ)")
    print("#" * 60)

    re_values = [100, 500, 1000]
    results = []

    for Re in re_values:
        print(f"\n  Re={Re}...")
        try:
            data = load_gt_data(args.data_dir, Re)
            vel_comps = data["velocity_components"]
            vel = np.stack(vel_comps, axis=-1)
            r = run_sindy_discovery(vel, data, seed=args.seed)
            r["Re"] = Re
            results.append(r)
            print(f"    F1={r['f1']:.2f}, equation: {r['equation'][:80]}...")
        except FileNotFoundError:
            print(f"    Data for Re={Re} not found — skipping")
        except Exception:
            traceback.print_exc()

    print_table(
        "Reynolds Number Ablation",
        results, "Re",
        ["f1", "r_squared", "n_active", "max_coeff_error"],
    )
    return results


def ablation_sindy(args: AblationArgs) -> list[dict]:
    """ABLATION E: SINDy method comparison."""
    print("\n" + "#" * 60)
    print("  ABLATION E: SINDy Methods (Re=100)")
    print("#" * 60)

    data = load_gt_data(args.data_dir, 100)
    vel_comps = data["velocity_components"]
    clean = np.stack(vel_comps, axis=-1)
    std = float(np.std(clean))
    rng = np.random.default_rng(args.seed)
    noisy = clean + rng.normal(0, 0.1 * std, size=clean.shape)

    methods = ["stlsq", "ensemble"]
    conditions = [
        ("clean", clean),
        ("10% noise", noisy),
    ]

    results = []
    for cond_name, vel in conditions:
        for method in methods:
            print(f"\n  {method} on {cond_name}...")
            try:
                r = run_sindy_discovery(vel, data, method=method, seed=args.seed)
                r["variant"] = f"{method}/{cond_name}"
                results.append(r)
                print(f"    F1={r['f1']:.2f}, R²={r['r_squared']:.4f}")
            except Exception:
                traceback.print_exc()

    print_table(
        "SINDy Method Comparison",
        results, "variant",
        ["f1", "precision", "recall", "r_squared", "max_coeff_error"],
    )
    return results


def ablation_3d_discovery(args: AblationArgs) -> list[dict]:
    """ABLATION F: 3D PDE discovery with vortex stretching."""
    print("\n" + "#" * 60)
    print("  ABLATION F: 3D Discovery (oracle, vorticity form)")
    print("#" * 60)

    re_values = [100]
    results = []

    for Re in re_values:
        print(f"\n  3D Re={Re}...")
        try:
            data = load_gt_data(args.data_dir, Re, spatial_dim=3)
            vel_comps = data["velocity_components"]
            vel = np.stack(vel_comps, axis=-1)
            print(f"    Data shape: {vel.shape}")

            r = run_sindy_discovery(
                vel, data, spatial_dim=3,
                num_subsamples=100000, seed=args.seed,
            )
            r["Re"] = Re
            r["spatial_dim"] = 3
            results.append(r)

            print(f"    F1={r['f1']:.2f} (P={r['precision']:.2f} R={r['recall']:.2f})")
            print(f"    Active terms: {r['n_active']}, Spurious: {r['n_spurious']}")
            print(f"    R²={r['r_squared']:.4f}")

            # Show discovered equations
            for part in r["equation"].split(" | "):
                print(f"    {part}")

        except FileNotFoundError:
            print(f"    3D data for Re={Re} not found — skipping")
            print(f"    Generate with: python scripts/generate_synthetic.py --spatial-dim 3 --re {Re}")
        except Exception:
            traceback.print_exc()

    if results:
        print_table(
            "3D Discovery (Vortex Stretching)",
            results, "Re",
            ["f1", "precision", "recall", "n_active", "n_spurious"],
        )
    return results


# ======================================================================
# Main
# ======================================================================


ABLATIONS = {
    "denoising": ablation_denoising,
    "resolution": ablation_resolution,
    "noise": ablation_noise,
    "reynolds": ablation_reynolds,
    "sindy": ablation_sindy,
    "3d_discovery": ablation_3d_discovery,
}


def main() -> None:
    """Run selected ablation experiments."""
    import tyro

    args = tyro.cli(AblationArgs)
    np.random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.ablation == "all":
        # Run 2D ablations by default; 3D requires explicit selection
        to_run = [k for k in ABLATIONS if k != "3d_discovery"]
    else:
        to_run = [s.strip() for s in args.ablation.split(",")]

    all_results = {}
    total_t0 = time.perf_counter()

    for name in to_run:
        if name not in ABLATIONS:
            print(f"Unknown ablation: {name}. Options: {list(ABLATIONS.keys())}")
            continue

        t0 = time.perf_counter()
        try:
            results = ABLATIONS[name](args)
            all_results[name] = results
        except Exception:
            traceback.print_exc()
            print(f"  Ablation '{name}' FAILED")
        elapsed = time.perf_counter() - t0
        print(f"\n  [{name}] completed in {elapsed:.1f}s")

    total_elapsed = time.perf_counter() - total_t0

    # Save all results
    out_path = output_dir / "ablation_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {out_path}")
    print(f"Total time: {total_elapsed:.1f}s")


if __name__ == "__main__":
    main()
