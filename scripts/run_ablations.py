#!/usr/bin/env python
"""Run ablation experiments for VideoPDE.

Systematically evaluates: denoising methods, grid resolution, noise
sensitivity, Reynolds number, and SINDy variants.

Usage:
    python scripts/run_ablations.py --ablation all
    python scripts/run_ablations.py --ablation noise
    python scripts/run_ablations.py --ablation denoising,reynolds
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
    {denoising, resolution, noise, reynolds, sindy}."""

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


def load_gt_data(data_dir: str, Re: int) -> dict:
    """Load ground truth data for a given Reynolds number."""
    path = Path(data_dir) / f"re{Re}" / "ground_truth.npz"
    if not path.exists():
        raise FileNotFoundError(f"Data not found: {path}")
    data = dict(np.load(path))
    for k in ["Re", "nu", "domain_size"]:
        if k in data:
            data[k] = float(data[k])
    if "spatial_dim" in data:
        data["spatial_dim"] = int(data["spatial_dim"])
    return data


def run_sindy_discovery(
    velocity: np.ndarray,
    data: dict,
    method: str = "stlsq",
    threshold: float = 0.005,
    alpha: float = 1e-6,
    normalize: bool = False,
    seed: int = 42,
) -> dict:
    """Run SINDy discovery and return metrics.

    Args:
        velocity: (*spatial, T, D) velocity field.
        data: Ground truth data dict.
        method: 'stlsq', 'ensemble', or 'weak'.
        threshold: STLSQ threshold.
        alpha: Ridge alpha.
        normalize: Normalize columns.
        seed: Random seed.

    Returns:
        Dict with 'f1', 'precision', 'recall', 'n_active', 'n_spurious',
        'max_coeff_error', 'r_squared', 'equation', 'coefficients'.
    """
    from videopde.discovery import (
        CandidateLibrary,
        SINDyDiscoverer,
        get_vorticity_ns_ground_truth,
        subsample_data,
    )

    Re = data["Re"]
    nu = data["nu"]
    domain_size = data["domain_size"]
    N = velocity.shape[0]
    dt = float(data["t"][1] - data["t"][0])
    dx = domain_size / N

    lib = CandidateLibrary(poly_degree=2, deriv_order=2, include_advection=True, spatial_dim=2)
    vel_dict = {"velocity": velocity, "dt": dt}
    if "omega" in data:
        vel_dict["omega"] = data["omega"]

    theta, domegadt, feature_names = lib.build_vorticity(vel_dict, (dx, dx))
    theta_sub, target_sub = subsample_data(theta, domegadt, 10000, seed=seed)

    discoverer = SINDyDiscoverer(
        threshold=threshold, max_iter=50, alpha=alpha, normalize=normalize,
    )

    rhs = target_sub[:, 0] if target_sub.ndim > 1 else target_sub.ravel()

    if method == "stlsq":
        eq = discoverer.discover_stlsq(theta_sub, rhs, feature_names, "omega")
    elif method == "ensemble":
        eq = discoverer.discover_ensemble(theta_sub, rhs, feature_names, "omega", seed=seed)
    elif method == "weak":
        eq = discoverer.discover_weak_sindy(
            velocity, (dx, dx), dt, feature_names,
            component_idx=0, component_name="omega",
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    gt_terms_dict, _ = get_vorticity_ns_ground_truth(2, Re, feature_names)
    gt = gt_terms_dict.get("domega/dt", {})
    metrics = eq.compare_to_ground_truth(gt)

    # Max coefficient error for true positives
    max_err = 0.0
    if metrics["per_term_error"]:
        max_err = max(metrics["per_term_error"].values())

    return {
        "f1": metrics["f1"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "n_active": len(eq.active_terms),
        "n_spurious": len(metrics["false_positives"]),
        "max_coeff_error": max_err,
        "r_squared": eq.r_squared,
        "equation": eq.to_symbolic(),
        "coefficients": {
            eq.feature_names[i]: float(eq.coefficients[i])
            for i in eq.active_terms
        },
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
    u, v = data["u"], data["v"]
    clean = np.stack([u, v], axis=-1)  # (N, N, T, 2)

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
    for t in range(noisy.shape[2]):
        for d in range(noisy.shape[3]):
            blurred[:, :, t, d] = gaussian_filter(noisy[:, :, t, d], sigma=1.0)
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
    u, v = data["u"], data["v"]  # (64, 64, T)
    T = u.shape[-1]

    resolutions = [16, 32, 64]
    # Only test 128 if data is that big
    if u.shape[0] >= 128:
        resolutions.append(128)

    results = []
    for res in resolutions:
        print(f"\n  Resolution: {res}x{res}...")
        # Downsample by slicing (periodic data, so this is valid)
        step = max(1, u.shape[0] // res)
        u_ds = u[::step, ::step, :]
        v_ds = v[::step, ::step, :]
        # Adjust omega if present
        data_ds = dict(data)
        if "omega" in data:
            data_ds["omega"] = data["omega"][::step, ::step, :]
        data_ds["u"] = u_ds
        data_ds["v"] = v_ds
        # Adjust x, y coords
        data_ds["x"] = data["x"][::step]
        data_ds["y"] = data["y"][::step]

        vel = np.stack([u_ds, v_ds], axis=-1)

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
    print("  ABLATION C: Noise Sensitivity (Re=100, 64x64, STLSQ)")
    print("#" * 60)

    data = load_gt_data(args.data_dir, 100)
    u, v = data["u"], data["v"]
    clean = np.stack([u, v], axis=-1)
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
    print("  ABLATION D: Reynolds Number (oracle, 64x64, STLSQ)")
    print("#" * 60)

    re_values = [100, 500, 1000]
    results = []

    for Re in re_values:
        print(f"\n  Re={Re}...")
        try:
            data = load_gt_data(args.data_dir, Re)
            u, v = data["u"], data["v"]
            vel = np.stack([u, v], axis=-1)
            r = run_sindy_discovery(vel, data, seed=args.seed)
            r["Re"] = Re
            results.append(r)
            print(f"    F1={r['f1']:.2f}, equation: {r['equation']}")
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
    u, v = data["u"], data["v"]
    clean = np.stack([u, v], axis=-1)
    std = float(np.std(clean))
    rng = np.random.default_rng(args.seed)
    noisy = clean + rng.normal(0, 0.1 * std, size=clean.shape)

    methods = ["stlsq", "ensemble"]
    # weak-form is slow, include but note it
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


# ======================================================================
# Main
# ======================================================================


ABLATIONS = {
    "denoising": ablation_denoising,
    "resolution": ablation_resolution,
    "noise": ablation_noise,
    "reynolds": ablation_reynolds,
    "sindy": ablation_sindy,
}


def main() -> None:
    """Run selected ablation experiments."""
    import tyro

    args = tyro.cli(AblationArgs)
    np.random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.ablation == "all":
        to_run = list(ABLATIONS.keys())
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
