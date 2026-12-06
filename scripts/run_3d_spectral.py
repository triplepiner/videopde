#!/usr/bin/env python
"""3D vorticity discovery: finite-difference vs spectral derivatives.

The FD-based 3D run recovers every ground-truth term (recall 1.0) but
also picks up spurious cross-diffusion terms because 2nd-order FD error
on a 64³ grid is comparable to ν∇²ω.  This script reruns the same
oracle discovery with FFT derivatives (the data is periodic) and
compares the two.

Usage:
    python scripts/run_3d_spectral.py
    python scripts/run_3d_spectral.py --re 100 500 --n-time 40
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from videopde.discovery import (
    CandidateLibrary,
    SINDyDiscoverer,
    get_vorticity_ns_ground_truth,
    subsample_data,
)
from videopde.utils.derivatives import FiniteDifferenceOperators
from videopde.utils.spectral_derivatives import SpectralDerivatives
from videopde.utils.synthetic_renderer import load_ground_truth


def _fourth_order_target(vel, ops, dt):
    """∂ω/∂t with the 5-point (4th-order) stencil, for interior times 2..T-3."""
    T = vel.shape[3]
    om = np.stack([np.stack(ops.curl(*(vel[..., t, i] for i in range(3))), -1) for t in range(T)], 3)
    d = (-om[..., 4:, :] + 8 * om[..., 3:-1, :] - 8 * om[..., 1:-3, :] + om[..., :-4, :]) / (12 * dt)
    return d.reshape(-1, 3)  # rows ordered (x, y, z, t)


def _band_project(f, N):
    """Zero all Fourier modes outside the resolved 2/3 band, per time slice."""
    k = np.fft.fftfreq(N, 1.0 / N)
    m1 = np.abs(k) <= N // 3
    mask = m1[:, None, None] & m1[None, :, None] & m1[None, None, :]
    F = np.fft.fftn(f, axes=(0, 1, 2))
    F *= mask.reshape(mask.shape + (1,) * (f.ndim - 3))
    return np.fft.ifftn(F, axes=(0, 1, 2)).real


def discover_3d(vel, data, deriv, threshold, n_sub, seed=42, time_order=2):
    """deriv: 'fd', 'spectral', or 'band' (spectral + both sides of the
    regression projected onto the resolved band |k_i| <= N/3)."""
    Re = float(data["Re"])
    N = vel.shape[0]
    dx = float(data["domain_size"]) / N
    dt = float(data["time"][1] - data["time"][0])
    spacings = (dx, dx, dx)
    ops = FiniteDifferenceOperators(*spacings) if deriv == "fd" else SpectralDerivatives(*spacings)
    if deriv == "band":
        vel = np.stack([_band_project(vel[..., c], N) for c in range(3)], -1)

    lib = CandidateLibrary(poly_degree=2, deriv_order=2, include_advection=True, spatial_dim=3)
    theta, target, feat = lib.build_vorticity({"velocity": vel, "dt": dt}, spacings, ops)
    if deriv == "band":
        T_in = vel.shape[3] - 2
        theta = theta.reshape(N, N, N, T_in, -1)
        for j in range(theta.shape[-1]):
            theta[..., j] = _band_project(theta[..., j], N)
        theta = theta.reshape(-1, theta.shape[-1])
    if time_order == 4:
        # library rows cover t=1..T-2; keep t=2..T-3 and swap in the 4th-order target
        T_in = vel.shape[3] - 2
        keep = np.tile(np.r_[False, np.ones(T_in - 2, bool), False], theta.shape[0] // T_in)
        theta = theta[keep]
        target = _fourth_order_target(vel, ops, dt)
    theta, target = subsample_data(theta, target, n_sub, seed=seed)
    gt_all, _ = get_vorticity_ns_ground_truth(3, Re, feat)

    disc = SINDyDiscoverer(threshold=threshold, max_iter=50, alpha=1e-6, normalize=False)
    eqs, mets = [], []
    for i, c in enumerate(["omega_x", "omega_y", "omega_z"]):
        eq = disc.discover_stlsq(theta, target[:, i], feat, c)
        eqs.append(eq)
        mets.append(eq.compare_to_ground_truth(gt_all.get(f"d{c}/dt", {})))

    errs = [e for m in mets for e in m["per_term_error"].values()]
    # Per-term-class mean error (diffusion / advection / stretching)
    cls = {"diffusion": [], "advection": [], "stretching": []}
    for m in mets:
        for name, e in m["per_term_error"].items():
            if name.startswith("d2"):
                cls["diffusion"].append(e)
            elif name.startswith(("u*", "v*", "w*")):
                cls["advection"].append(e)
            else:
                cls["stretching"].append(e)
    return {
        "Re": Re,
        "deriv": deriv,
        "time_order": time_order,
        "threshold": threshold,
        "f1": float(np.mean([m["f1"] for m in mets])),
        "precision": float(np.mean([m["precision"] for m in mets])),
        "recall": float(np.mean([m["recall"] for m in mets])),
        "n_active": sum(len(e.active_terms) for e in eqs),
        "n_spurious": sum(len(m["false_positives"]) for m in mets),
        "n_gt": sum(len(gt_all.get(f"d{c}/dt", {})) for c in ["omega_x", "omega_y", "omega_z"]),
        "max_coeff_error": float(max(errs)) if errs else float("nan"),
        "mean_coeff_error": float(np.mean(errs)) if errs else float("nan"),
        "class_mean_error": {k: float(np.mean(v)) if v else None for k, v in cls.items()},
        "r_squared": float(np.mean([e.r_squared for e in eqs])),
        "equation": " | ".join(e.to_symbolic() for e in eqs),
        "n_library": len(feat),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--re", nargs="+", type=int, default=[100, 500])
    p.add_argument("--n-time", type=int, default=40)
    p.add_argument("--n-sub", type=int, default=100_000)
    p.add_argument("--configs", nargs="+", default=["fd:2", "spectral:2", "band:2"],
                   help="deriv:time_order pairs")
    p.add_argument("--output", default="results/3d_spectral_vs_fd.json")
    args = p.parse_args()

    results = []
    for Re in args.re:
        data = load_ground_truth(Path("data/synthetic") / f"3d_re{Re}" / "ground_truth.npz")
        vel = np.stack(data["velocity_components"], axis=-1)[..., : args.n_time, :]
        nu = 1.0 / Re
        threshold = nu / 2
        for cfg in args.configs:
            deriv, order = cfg.split(":")
            t0 = time.time()
            r = discover_3d(vel, data, deriv, threshold, args.n_sub, time_order=int(order))
            r["seconds"] = time.time() - t0
            r["n_time"] = args.n_time
            r["t_end"] = float(data["time"][args.n_time - 1])
            results.append(r)
            print(f"Re={Re} {deriv:8s} t{order} F1={r['f1']:.3f} P={r['precision']:.2f} "
                  f"R={r['recall']:.2f} spurious={r['n_spurious']} "
                  f"maxerr={r['max_coeff_error']:.3f} meanerr={r['mean_coeff_error']:.4f} "
                  f"({r['seconds']:.0f}s)")
            print(f"    class err: {r['class_mean_error']}")
            Path(args.output).write_text(json.dumps(results, indent=2))
    print(f"→ wrote {args.output}")


if __name__ == "__main__":
    main()
