#!/usr/bin/env python
"""Generate publication-quality figures for VideoPDE.

Reads experiment results from results/ and creates figures in
results/figures/ as both PDF and PNG (300 DPI).

Usage:
    python scripts/generate_figures.py
    python scripts/generate_figures.py --results-dir results/ablations
    python scripts/generate_figures.py --figure denoising_bars,noise_curve
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class FigureArgs:
    """Arguments for figure generation."""

    results_dir: str = "results/ablations"
    """Directory containing ablation_results.json."""

    output_dir: str = "results/figures"
    """Directory for generated figures."""

    figure: str = "all"
    """Comma-separated figure names or 'all'."""

    dpi: int = 300
    """Output resolution."""


# ======================================================================
# Style setup
# ======================================================================


def setup_style():
    """Configure matplotlib for publication-quality output."""
    import matplotlib.pyplot as plt
    import matplotlib

    plt.rcParams.update({
        "font.size": 11,
        "font.family": "serif",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    })


def save_fig(fig, output_dir: Path, name: str, dpi: int = 300):
    """Save figure as PDF and PNG."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{name}.pdf", dpi=dpi)
    fig.savefig(output_dir / f"{name}.png", dpi=dpi)
    print(f"  Saved: {name}.pdf, {name}.png")
    import matplotlib.pyplot as plt
    plt.close(fig)


# ======================================================================
# Figure generators
# ======================================================================


def fig_pipeline_diagram(output_dir: Path, dpi: int):
    """Fig 1: Pipeline schematic — 5 boxes with arrows."""
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    fig, ax = plt.subplots(figsize=(10, 2.5))
    ax.set_xlim(-0.5, 10.5)
    ax.set_ylim(-0.5, 2)
    ax.set_aspect("equal")
    ax.axis("off")

    stages = [
        ("Multi-view\nVideo", "#4C72B0"),
        ("4D Gaussian\nReconstruction", "#55A868"),
        ("Velocity\nExtraction +\nDenoising", "#C44E52"),
        ("SINDy\nDiscovery", "#8172B3"),
        ("PINN\nValidation", "#CCB974"),
    ]

    box_w, box_h = 1.6, 1.4
    gap = 0.45
    x0 = 0.0

    for i, (label, color) in enumerate(stages):
        x = x0 + i * (box_w + gap)
        rect = mpatches.FancyBboxPatch(
            (x, 0.3), box_w, box_h,
            boxstyle="round,pad=0.1",
            facecolor=color, edgecolor="black",
            alpha=0.85, linewidth=1.2,
        )
        ax.add_patch(rect)
        ax.text(
            x + box_w / 2, 0.3 + box_h / 2, label,
            ha="center", va="center", fontsize=9,
            fontweight="bold", color="white",
        )

        # Arrow
        if i < len(stages) - 1:
            ax.annotate(
                "", xy=(x + box_w + gap * 0.15, 1.0),
                xytext=(x + box_w + 0.02, 1.0),
                arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"),
            )

    ax.text(5.0, -0.2, "VideoPDE Pipeline", ha="center", fontsize=12, style="italic")
    save_fig(fig, output_dir, "pipeline_diagram", dpi)


def fig_denoising_bars(output_dir: Path, results: dict, dpi: int):
    """Fig 2: Bar chart of F1 score by denoising method."""
    import matplotlib.pyplot as plt

    data = results.get("denoising", [])
    if not data:
        print("  No denoising ablation data found — skipping")
        return

    methods = [r["method"] for r in data]
    f1_scores = [r["f1"] for r in data]
    n_spurious = [r["n_spurious"] for r in data]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.5))

    colors = ["#C44E52", "#CCB974", "#55A868"][:len(methods)]
    bars = ax1.bar(methods, f1_scores, color=colors, edgecolor="black", linewidth=0.8)
    ax1.set_ylabel("F1 Score")
    ax1.set_title("Term Recovery (F1)")
    ax1.set_ylim(0, 1.05)
    for bar, val in zip(bars, f1_scores):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.02,
                 f"{val:.2f}", ha="center", fontsize=10)

    bars2 = ax2.bar(methods, n_spurious, color=colors, edgecolor="black", linewidth=0.8)
    ax2.set_ylabel("Spurious Terms")
    ax2.set_title("False Positives")
    for bar, val in zip(bars2, n_spurious):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.1,
                 str(val), ha="center", fontsize=10)

    fig.suptitle("Denoising Method Comparison (Re=100, 10% noise)", fontsize=12)
    fig.tight_layout()
    save_fig(fig, output_dir, "denoising_bars", dpi)


def fig_noise_curve(output_dir: Path, results: dict, dpi: int):
    """Fig 3: Coefficient error vs noise level."""
    import matplotlib.pyplot as plt

    data = results.get("noise", [])
    if not data:
        print("  No noise ablation data found — skipping")
        return

    noise_pcts = [r["noise_level"] * 100 for r in data]
    f1 = [r["f1"] for r in data]
    max_err = [r["max_coeff_error"] for r in data]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5))

    ax1.plot(noise_pcts, f1, "o-", color="#4C72B0", linewidth=2, markersize=6)
    ax1.set_xlabel("Noise Level (%)")
    ax1.set_ylabel("F1 Score")
    ax1.set_title("Structure Recovery")
    ax1.set_ylim(-0.05, 1.1)
    ax1.axhline(1.0, color="gray", linestyle=":", alpha=0.5)

    ax2.plot(noise_pcts, max_err, "s-", color="#C44E52", linewidth=2, markersize=6)
    ax2.set_xlabel("Noise Level (%)")
    ax2.set_ylabel("Max Coefficient Error")
    ax2.set_title("Coefficient Accuracy")

    fig.suptitle("Noise Sensitivity (Re=100, STLSQ)", fontsize=12)
    fig.tight_layout()
    save_fig(fig, output_dir, "noise_sensitivity", dpi)


def fig_reynolds_degradation(output_dir: Path, results: dict, dpi: int):
    """Fig 4: Coefficient error vs Reynolds number."""
    import matplotlib.pyplot as plt

    data = results.get("reynolds", [])
    if not data:
        print("  No Reynolds ablation data found — skipping")
        return

    re_vals = [r["Re"] for r in data]
    f1 = [r["f1"] for r in data]
    max_err = [r["max_coeff_error"] for r in data]

    fig, ax = plt.subplots(figsize=(5, 3.5))

    ax.plot(re_vals, f1, "o-", color="#4C72B0", linewidth=2, markersize=8, label="F1")
    ax.set_xlabel("Reynolds Number")
    ax.set_ylabel("F1 Score")
    ax.set_title("Discovery vs Turbulence")
    ax.set_ylim(-0.05, 1.1)
    ax.legend()

    fig.tight_layout()
    save_fig(fig, output_dir, "reynolds_degradation", dpi)


def fig_velocity_comparison(output_dir: Path, dpi: int):
    """Fig 5: 2x3 panel — GT vs noisy vs denoised for u, v."""
    import matplotlib.pyplot as plt

    gt_path = Path("data/synthetic/re100/ground_truth.npz")
    if not gt_path.exists():
        print("  No Re=100 data found — skipping velocity comparison")
        return

    data = np.load(gt_path)
    u, v = data["u"], data["v"]

    # Take middle timestep
    t_mid = u.shape[2] // 2
    u_gt = u[:, :, t_mid]
    v_gt = v[:, :, t_mid]

    # Create noisy version
    rng = np.random.default_rng(42)
    noise_level = 0.1
    u_noisy = u_gt + noise_level * np.std(u_gt) * rng.normal(size=u_gt.shape)
    v_noisy = v_gt + noise_level * np.std(v_gt) * rng.normal(size=v_gt.shape)

    # Simple denoised (Gaussian blur as placeholder)
    from scipy.ndimage import gaussian_filter
    u_denoised = gaussian_filter(u_noisy, sigma=1.0)
    v_denoised = gaussian_filter(v_noisy, sigma=1.0)

    fig, axes = plt.subplots(2, 3, figsize=(10, 6))

    panels = [
        (u_gt, "u (GT)"), (u_noisy, "u (10% noise)"), (u_denoised, "u (denoised)"),
        (v_gt, "v (GT)"), (v_noisy, "v (10% noise)"), (v_denoised, "v (denoised)"),
    ]

    for ax, (field, title) in zip(axes.flat, panels):
        vmax = max(abs(field.min()), abs(field.max()))
        im = ax.imshow(field.T, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"Velocity Fields (Re=100, t={t_mid})", fontsize=12)
    fig.tight_layout()
    save_fig(fig, output_dir, "velocity_comparison", dpi)


def fig_ensemble_confidence(output_dir: Path, results: dict, dpi: int):
    """Fig 6: Inclusion probabilities from ensemble SINDy."""
    import matplotlib.pyplot as plt

    sindy_data = results.get("sindy", [])
    # Find an ensemble result
    ensemble_result = None
    for r in sindy_data:
        if "ensemble" in r.get("variant", ""):
            ensemble_result = r
            break

    if ensemble_result is None:
        print("  No ensemble SINDy data found — generating from scratch...")
        try:
            gt_path = Path("data/synthetic/re100/ground_truth.npz")
            if not gt_path.exists():
                print("  No data — skipping")
                return
            data_dict = dict(np.load(gt_path))
            for k in ["Re", "nu", "domain_size"]:
                if k in data_dict:
                    data_dict[k] = float(data_dict[k])

            from videopde.discovery import (
                CandidateLibrary, SINDyDiscoverer, subsample_data,
            )
            u, v = data_dict["u"], data_dict["v"]
            vel = np.stack([u, v], axis=-1)
            N = vel.shape[0]
            dt = float(data_dict["t"][1] - data_dict["t"][0])
            dx = data_dict["domain_size"] / N

            lib = CandidateLibrary(poly_degree=2, deriv_order=2, include_advection=True, spatial_dim=2)
            vel_dict = {"velocity": vel, "dt": dt, "omega": data_dict["omega"]}
            theta, domegadt, fnames = lib.build_vorticity(vel_dict, (dx, dx))
            theta_sub, target_sub = subsample_data(theta, domegadt, 10000, seed=42)

            disc = SINDyDiscoverer(threshold=0.005, max_iter=50, alpha=1e-6, normalize=False)
            rhs = target_sub[:, 0] if target_sub.ndim > 1 else target_sub.ravel()
            eq = disc.discover_ensemble(theta_sub, rhs, fnames, "omega", seed=42)

            feature_names = fnames
            inclusion_prob = eq.confidence["inclusion_probability"]
        except Exception:
            print("  Failed to generate ensemble data — skipping")
            return
    else:
        print("  Using cached ensemble results")
        # Can't reconstruct inclusion probabilities from saved results
        # Fall back to generating
        return

    fig, ax = plt.subplots(figsize=(8, 4))

    x_pos = np.arange(len(feature_names))
    colors = ["#55A868" if p >= 0.5 else "#C44E52" for p in inclusion_prob]
    ax.bar(x_pos, inclusion_prob, color=colors, edgecolor="black", linewidth=0.5)
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1.2, label="Threshold (0.5)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(feature_names, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Inclusion Probability")
    ax.set_title("Ensemble SINDy: Term Inclusion (Re=100, clean data)")
    ax.set_ylim(0, 1.05)
    ax.legend()

    fig.tight_layout()
    save_fig(fig, output_dir, "ensemble_confidence", dpi)


# ======================================================================
# Main
# ======================================================================


def fig_3d_velocity_slices(output_dir: Path, dpi: int):
    """Fig 7: 2D slices through the 3D velocity volume."""
    import matplotlib.pyplot as plt

    gt_path = Path("data/synthetic/3d_re100/ground_truth.npz")
    if not gt_path.exists():
        print("  No 3D Re=100 data — skipping")
        return

    from videopde.utils.synthetic_renderer import load_ground_truth
    data = load_ground_truth(gt_path)
    vc = data["velocity_components"]
    u, v, w = vc[0], vc[1], vc[2]
    Nx, Ny, Nz, T = u.shape
    t_mid = T // 2

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))

    # Row 1: xy-plane at z=Nz/2
    z_mid = Nz // 2
    panels_top = [
        (u[:, :, z_mid, t_mid], f"u (z={z_mid})"),
        (v[:, :, z_mid, t_mid], f"v (z={z_mid})"),
        (w[:, :, z_mid, t_mid], f"w (z={z_mid})"),
    ]
    # Row 2: xz-plane at y=Ny/2
    y_mid = Ny // 2
    panels_bot = [
        (u[:, y_mid, :, t_mid], f"u (y={y_mid})"),
        (v[:, y_mid, :, t_mid], f"v (y={y_mid})"),
        (w[:, y_mid, :, t_mid], f"w (y={y_mid})"),
    ]

    for ax, (field, title) in zip(axes[0], panels_top):
        vmax = max(abs(field.min()), abs(field.max())) or 1.0
        im = ax.imshow(field.T, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("x"); ax.set_ylabel("y")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for ax, (field, title) in zip(axes[1], panels_bot):
        vmax = max(abs(field.min()), abs(field.max())) or 1.0
        im = ax.imshow(field.T, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("x"); ax.set_ylabel("z")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"3D Velocity Slices (Re=100, t={t_mid})", fontsize=12)
    fig.tight_layout()
    save_fig(fig, output_dir, "3d_velocity_slices", dpi)


def fig_vortex_stretching(output_dir: Path, dpi: int):
    """Fig 8: Vortex stretching vs advection magnitude over time."""
    import matplotlib.pyplot as plt

    gt_path = Path("data/synthetic/3d_re100/ground_truth.npz")
    if not gt_path.exists():
        print("  No 3D Re=100 data — skipping")
        return

    from videopde.utils.synthetic_renderer import load_ground_truth
    from videopde.utils.derivatives import FiniteDifferenceOperators

    data = load_ground_truth(gt_path)
    vc = data["velocity_components"]
    u, v, w = vc[0], vc[1], vc[2]
    coords = data["coordinates"]
    dx = float(coords[0][1] - coords[0][0])
    Nx, Ny, Nz, T = u.shape

    ops = FiniteDifferenceOperators(dx, dx, dx)

    adv_mag = np.zeros(T)
    stretch_mag = np.zeros(T)

    for t in range(T):
        ut, vt, wt = u[:,:,:,t], v[:,:,:,t], w[:,:,:,t]
        ox, oy, oz = ops.curl(ut, vt, wt)

        # Advection: (u·∇)ω for ω_z component
        doz_dx = ops.gradient(oz, 0)
        doz_dy = ops.gradient(oz, 1)
        doz_dz = ops.gradient(oz, 2)
        adv = np.sqrt((ut*doz_dx)**2 + (vt*doz_dy)**2 + (wt*doz_dz)**2)
        adv_mag[t] = adv.mean()

        # Stretching: (ω·∇)w for ω_z component
        dw_dx = ops.gradient(wt, 0)
        dw_dy = ops.gradient(wt, 1)
        dw_dz = ops.gradient(wt, 2)
        stretch = np.sqrt((ox*dw_dx)**2 + (oy*dw_dy)**2 + (oz*dw_dz)**2)
        stretch_mag[t] = stretch.mean()

    t_arr = data["time"]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(t_arr, adv_mag, "o-", color="#4C72B0", linewidth=2, markersize=4, label="Advection |(u·∇)ω|")
    ax.plot(t_arr, stretch_mag, "s-", color="#C44E52", linewidth=2, markersize=4, label="Stretching |(ω·∇)u|")
    ax.set_xlabel("Time")
    ax.set_ylabel("Mean Magnitude")
    ax.set_title("3D Vortex Stretching vs Advection (Re=100)")
    ax.legend()

    fig.tight_layout()
    save_fig(fig, output_dir, "vortex_stretching", dpi)


FIGURES = {
    "pipeline_diagram": lambda od, res, dpi: fig_pipeline_diagram(od, dpi),
    "denoising_bars": fig_denoising_bars,
    "noise_curve": fig_noise_curve,
    "reynolds_degradation": fig_reynolds_degradation,
    "velocity_comparison": lambda od, res, dpi: fig_velocity_comparison(od, dpi),
    "ensemble_confidence": fig_ensemble_confidence,
    "3d_velocity_slices": lambda od, res, dpi: fig_3d_velocity_slices(od, dpi),
    "vortex_stretching": lambda od, res, dpi: fig_vortex_stretching(od, dpi),
}


def main() -> None:
    """Generate all or selected figures."""
    import tyro

    args = tyro.cli(FigureArgs)
    setup_style()

    output_dir = Path(args.output_dir)
    results_path = Path(args.results_dir) / "ablation_results.json"

    results = {}
    if results_path.exists():
        with open(results_path) as f:
            results = json.load(f)
        print(f"Loaded results from {results_path}")
        print(f"  Available ablations: {list(results.keys())}")
    else:
        print(f"No results file at {results_path} — figures that need data will be skipped")

    if args.figure == "all":
        to_generate = list(FIGURES.keys())
    else:
        to_generate = [s.strip() for s in args.figure.split(",")]

    for name in to_generate:
        if name not in FIGURES:
            print(f"Unknown figure: {name}. Options: {list(FIGURES.keys())}")
            continue
        print(f"\nGenerating: {name}...")
        try:
            fn = FIGURES[name]
            # Some figures don't need results
            import inspect
            params = inspect.signature(fn).parameters
            if len(params) == 2:
                fn(output_dir, args.dpi)
            else:
                fn(output_dir, results, args.dpi)
        except Exception as e:
            print(f"  FAILED: {e}")
            import traceback
            traceback.print_exc()

    print(f"\nFigures saved to {output_dir}/")


if __name__ == "__main__":
    main()
