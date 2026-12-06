#!/usr/bin/env python
"""Figures for the extended paper and symposium poster.

Reads the JSON results written by run_burgers.py, run_reaction_diffusion.py,
run_3d_spectral.py and the auto-threshold / spectral-vs-FD runs, plus the
synthetic ground-truth fields, and writes PDF + PNG figures to
results/figures/.

Usage:
    python scripts/make_paper_figures.py
    python scripts/make_paper_figures.py --only systems,fhn_noise
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path("results/figures")
RES = Path("results")

NAVY = "#1d3557"
BLUE = "#457b9d"
TEAL = "#2a9d8f"
ORANGE = "#e76f51"
GOLD = "#e9c46a"
GRAY = "#8d99ae"


def setup_style():
    plt.rcParams.update({
        "font.size": 10,
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 10,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=250)
    fig.savefig(OUT / f"{name}.svg")
    plt.close(fig)
    print(f"  saved {name}")


def _load_json(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


# ----------------------------------------------------------------------
# Pipeline diagram
# ----------------------------------------------------------------------


def fig_pipeline():
    stages = [
        ("Multi-view\nvideo", "observations", NAVY),
        ("4D Gaussian\nSplatting", "dynamic scene", BLUE),
        ("Velocity field\n+ denoising", r"$\mathbf{u}(\mathbf{x},t)$", TEAL),
        ("Sparse regression\n(SINDy)", r"$\partial_t\omega=\Theta\,\xi$", ORANGE),
        ("Spectral forward\nvalidation", "unseen future", "#9c6644"),
    ]
    fig, ax = plt.subplots(figsize=(11, 1.9))
    ax.set_xlim(0, 10.3)
    ax.set_ylim(0, 1.9)
    ax.axis("off")
    w, h, gap = 1.8, 1.05, 0.3
    for i, (title, sub, c) in enumerate(stages):
        x = 0.1 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0.55), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=c, ec="none"))
        ax.text(x + w / 2, 0.55 + h * 0.62, title, ha="center", va="center",
                color="white", fontsize=9.5, fontweight="bold")
        ax.text(x + w / 2, 0.55 + h * 0.18, sub, ha="center", va="center",
                color="white", fontsize=9, alpha=0.95)
        if i < len(stages) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.04, 0.55 + h / 2), (x + w + gap - 0.04, 0.55 + h / 2),
                                         arrowstyle="-|>", mutation_scale=14, color="#333", lw=1.6))
        ax.text(x + w / 2, 0.3, f"Stage {i}" if i else "Input", ha="center", fontsize=8.5, color="#555")
    ax.annotate("", xy=(0.1 + 3 * (w + gap) + w / 2, 1.72), xytext=(0.1 + 1 * (w + gap) + w / 2, 1.72),
                arrowprops=dict(arrowstyle="-", color=GRAY, lw=1, ls="--"))
    ax.text(0.1 + 2 * (w + gap) + w / 2, 1.78, "this work: oracle fields → equations (Stages 2–4)",
            ha="center", fontsize=8.5, color="#555", style="italic")
    save(fig, "pipeline_diagram")


# ----------------------------------------------------------------------
# Four systems, one pipeline
# ----------------------------------------------------------------------


def _spectral_curl_3d(u, v, w, L=2 * np.pi):
    N = u.shape[0]
    k = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
    KX, KY, KZ = np.meshgrid(k, k, k, indexing="ij")
    d = lambda f, K: np.fft.ifftn(1j * K * np.fft.fftn(f)).real
    return d(w, KY) - d(v, KZ), d(u, KZ) - d(w, KX), d(v, KX) - d(u, KY)


def fig_systems(grid=False):
    from videopde.utils.burgers_solver import SpectralBurgersSolver

    if grid:
        fig, axes = plt.subplots(2, 2, figsize=(6.4, 5.6))
        axes = axes.ravel()
    else:
        fig, axes = plt.subplots(1, 4, figsize=(11, 2.9))
    for a in axes:
        a.grid(False)

    # (a) Burgers space-time
    b = SpectralBurgersSolver(nu=0.01, N=256).solve(T_final=1.5, N_snapshots=150)
    ub = b["velocity"][..., 0]
    im = axes[0].imshow(ub.T, origin="lower", aspect="auto", cmap="coolwarm",
                        extent=[0, 2 * np.pi, 0, b["time"][-1]])
    axes[0].set_xlabel("$x$")
    axes[0].set_ylabel("$t$")
    axes[0].set_title("(a) 1D Burgers, $\\nu=0.01$")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.03)

    # (b) FHN activator
    fhn = Path("data/synthetic/fhn/ground_truth.npz")
    if fhn.exists():
        d = np.load(fhn)
        ti = int(np.argmin(np.abs(d["t"] - 2.0)))
        im = axes[1].imshow(d["u"][..., ti].T, origin="lower", cmap="PuOr_r",
                            extent=[0, 2 * np.pi, 0, 2 * np.pi])
        fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.03)
    axes[1].set_title("(b) FitzHugh–Nagumo $u$, $t=2$")

    # (c) 2D NS vorticity at Re=1000
    d2 = np.load("data/synthetic/re1000/ground_truth.npz")
    om = d2["omega"][..., -1]
    lim = np.abs(om).max()
    im = axes[2].imshow(om.T, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim,
                        extent=[0, 2 * np.pi, 0, 2 * np.pi])
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.03)
    axes[2].set_title("(c) 2D Navier–Stokes $\\omega$, Re=1000")

    # (d) 3D NS vorticity magnitude, mid-plane
    d3 = np.load("data/synthetic/3d_re100/ground_truth.npz")
    ti = 39
    u, v, w = (d3[f"velocity_{i}"][..., ti] for i in range(3))
    ox, oy, oz = _spectral_curl_3d(u, v, w)
    mag = np.sqrt(ox**2 + oy**2 + oz**2)[:, :, u.shape[2] // 2]
    im = axes[3].imshow(mag.T, origin="lower", cmap="magma",
                        extent=[0, 2 * np.pi, 0, 2 * np.pi])
    fig.colorbar(im, ax=axes[3], fraction=0.046, pad=0.03)
    axes[3].set_title("(d) 3D Navier–Stokes $|\\boldsymbol{\\omega}|$, $z=\\pi$")
    for a in axes[1:]:
        a.set_xlabel("$x$")
        a.set_ylabel("$y$")
    fig.tight_layout()
    save(fig, "systems_gallery_2x2" if grid else "systems_gallery")


# ----------------------------------------------------------------------
# Spectral vs FD derivatives
# ----------------------------------------------------------------------


def fig_spectral_vs_fd():
    s2 = _load_json("spectral_vs_fd.json")
    s3 = _load_json("3d_spectral_vs_fd.json")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))

    # (a) 2D NS per-term coefficient error
    terms = ["d2omega/dx2", "d2omega/dy2", "u*domega/dx", "v*domega/dy"]
    labels = [r"$\omega_{xx}$", r"$\omega_{yy}$", r"$u\omega_x$", r"$v\omega_y$"]
    gt = {"d2omega/dx2": 0.01, "d2omega/dy2": 0.01, "u*domega/dx": -1, "v*domega/dy": -1}
    x = np.arange(len(terms))
    for j, (k, c, lab) in enumerate([("FD", GRAY, "finite diff."), ("spectral", TEAL, "spectral")]):
        e = [100 * abs(s2[k]["coefficients"][t] - gt[t]) / abs(gt[t]) for t in terms]
        axes[0].bar(x + (j - 0.5) * 0.38, e, 0.38, color=c, label=lab)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("coefficient error (%)")
    axes[0].set_title("(a) 2D NS, Re=100")
    axes[0].legend()

    # (b) 3D NS: true vs spurious terms
    if s3:
        rows = [r for r in s3]
        names = [f"Re={int(r['Re'])}\n{'FD' if r['deriv'] == 'fd' else 'spectral'}" for r in rows]
        tp = [r["n_active"] - r["n_spurious"] for r in rows]
        sp = [r["n_spurious"] for r in rows]
        xx = np.arange(len(rows))
        axes[1].bar(xx, tp, 0.6, color=NAVY, label="true terms found")
        axes[1].bar(xx, sp, 0.6, bottom=tp, color=ORANGE, label="spurious terms")
        for i, r in enumerate(rows):
            axes[1].text(i, tp[i] + sp[i] + 0.8, f"F1={r['f1']:.2f}", ha="center", fontsize=8)
        axes[1].axhline(rows[0]["n_gt"], color="k", lw=0.8, ls=":")
        axes[1].set_xticks(xx, names, fontsize=8)
        axes[1].set_ylabel("# active terms (3 eqs)")
        axes[1].set_ylim(0, max(a + b for a, b in zip(tp, sp)) * 1.45)
        axes[1].legend(fontsize=8, loc="upper left", ncol=2)
    axes[1].set_title("(b) 3D NS vorticity, 55-term library")
    fig.tight_layout()
    save(fig, "spectral_vs_fd")


# ----------------------------------------------------------------------
# FHN noise robustness
# ----------------------------------------------------------------------


def fig_fhn_noise():
    r = _load_json("reaction_diffusion_results.json")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    style = {
        ("spectral", "none"): ("no denoising", GRAY, "o"),
        ("spectral", "gauss"): ("Gaussian blur", GOLD, "s"),
        ("spectral", "lowpass"): ("spectral low-pass", TEAL, "D"),
    }
    for key, (lab, c, m) in style.items():
        runs = [x for x in r["runs"] if (x["deriv"], x["smooth"]) == key]
        nz = [100 * x["noise"] for x in runs]
        axes[0].plot(nz, [x["f1"] for x in runs], marker=m, color=c, label=lab, lw=1.8)
        axes[1].plot(nz, [100 * x["mean_coeff_error"] for x in runs], marker=m, color=c, lw=1.8)
    axes[0].set_xlabel("noise level (%)")
    axes[0].set_ylabel("F1 (both equations)")
    axes[0].set_ylim(0.35, 1.05)
    axes[0].legend(fontsize=8, loc="center right")
    axes[0].set_title("(a) structure recovery")
    axes[1].set_xlabel("noise level (%)")
    axes[1].set_ylabel("mean coeff. error (%)")
    axes[1].set_yscale("log")
    axes[1].set_title("(b) coefficient accuracy")

    fig.tight_layout()
    save(fig, "fhn_noise")


# ----------------------------------------------------------------------
# Auto threshold
# ----------------------------------------------------------------------


def fig_auto_threshold():
    a = _load_json("auto_threshold.json")
    re = np.array([x["Re"] for x in a])
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.loglog(re, 1 / re, color=NAVY, lw=1.5, ls="--", label=r"$\nu = 1/\mathrm{Re}$ (smallest true coeff.)")
    ax.loglog(re, [x["manual_lambda"] for x in a], "s", color=GRAY, label=r"hand-tuned $\lambda$")
    ax.loglog(re, [x["auto_lambda"] for x in a], "o-", color=ORANGE, label=r"auto $\lambda$ (BIC)")
    for x in a:
        ax.annotate(f"F1={x['auto_f1']:.0f}", (x["Re"], x["auto_lambda"]), textcoords="offset points",
                    xytext=(4, 6), fontsize=7, color=ORANGE)
    ax.set_xlabel("Reynolds number")
    ax.set_ylabel(r"threshold $\lambda$")
    ax.legend(fontsize=7)
    save(fig, "auto_threshold")


# ----------------------------------------------------------------------
# Forward validation across systems
# ----------------------------------------------------------------------


def fig_forward_all():
    rv = _load_json("rigorous_validation.json")
    r = _load_json("reaction_diffusion_results.json")
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    pts = rv["within_data_holdout"] + rv["beyond_data_prediction"]
    ax.semilogy([p["horizon"] for p in pts], [p["vel"]["rel_l2"] for p in pts], "-", color=BLUE,
                lw=1.8, label="2D NS (Re=100)")
    f = r["forward"]
    t = np.array(f["times"]) - f["times"][0]
    ax.semilogy(t[1:] / t[-1] * pts[-1]["horizon"], np.array(f["rel_l2_per_step"])[1:], "-", color=TEAL,
                lw=1.8, label="FitzHugh–Nagumo")
    ax.set_xlabel("prediction horizon (rescaled, NS units)")
    ax.set_ylabel(r"relative $L^2$ error")
    ax.legend(fontsize=8)
    save(fig, "forward_all")


def fig_forward_ns():
    rv = _load_json("rigorous_validation.json")
    pts = rv["within_data_holdout"] + rv["beyond_data_prediction"]
    h = np.array([p["horizon"] for p in pts])
    e = np.array([100 * p["vel"]["rel_l2"] for p in pts])
    b = rv["beyond_data_prediction"][0]["horizon"]
    fig, ax = plt.subplots(figsize=(5, 2.8))
    ax.axvspan(0, b, color=BLUE, alpha=0.10, lw=0)
    ax.axvspan(b, h.max() * 1.02, color=ORANGE, alpha=0.10, lw=0)
    ax.plot(h, e, "o-", color=NAVY, ms=3, lw=1.5)
    ax.text(b / 2, e.max() * 0.92, "held out\n(inside data)", ha="center", fontsize=8, color=BLUE)
    ax.text((b + h.max()) / 2, e.max() * 0.92, "beyond the data\n(true extrapolation)", ha="center",
            fontsize=8, color=ORANGE)
    ax.set_xlim(0, h.max() * 1.02)
    ax.set_ylim(0, e.max() * 1.12)
    ax.set_xlabel("prediction horizon (s)")
    ax.set_ylabel(r"relative $L^2$ error (%)")
    save(fig, "forward_ns")


FIGS = {
    "forward_ns": fig_forward_ns,
    "pipeline": fig_pipeline,
    "systems": fig_systems,
    "systems_2x2": lambda: fig_systems(grid=True),
    "spectral_vs_fd": fig_spectral_vs_fd,
    "fhn_noise": fig_fhn_noise,
    "auto_threshold": fig_auto_threshold,
    "forward_all": fig_forward_all,
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", default="all")
    args = p.parse_args()
    setup_style()
    names = FIGS if args.only == "all" else args.only.split(",")
    for n in names:
        FIGS[n]()


if __name__ == "__main__":
    main()
