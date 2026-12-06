#!/usr/bin/env python
"""Stress tests for 2D Navier-Stokes discovery.

Part 1 (--part library): replace the 10-term library with a 99-term one
    (all products of {1, u, v, ω, u², uv, v², uω, vω, ω²} with
    {1, ω_x, ω_y, ω_xx, ω_xy, ω_yy, ω_xxx, ω_xxy, ω_xyy, ω_yyy}) and check
    that the same 4 terms are still selected at Re = 100 / 500 / 1000.

Part 2 (--part noise): noise sweep with several random seeds, comparing
    finite differences, spectral derivatives, and spectral derivatives on
    velocity band-limited at an automatically chosen cutoff (where the
    radially averaged power spectrum meets the white-noise floor), with
    library and target projected onto the same band.

Usage:
    python scripts/run_stress_tests.py --part library
    python scripts/run_stress_tests.py --part noise --seeds 5
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np

from videopde.discovery import SINDyDiscoverer
from videopde.utils.derivatives import FiniteDifferenceOperators
from videopde.utils.spectral_derivatives import SpectralDerivatives
from videopde.utils.synthetic_renderer import load_ground_truth

GT_TERMS = ["d2omega/dx2", "d2omega/dy2", "u*domega/dx", "v*domega/dy"]


def gt_coeffs(Re):
    nu = 1.0 / Re
    return {"d2omega/dx2": nu, "d2omega/dy2": nu, "u*domega/dx": -1.0, "v*domega/dy": -1.0}


# ----------------------------------------------------------------------
# Library construction on sampled points
# ----------------------------------------------------------------------


def _fields(vel, ops, dt, tidx):
    """Spatial fields at interior times ``tidx`` and ∂ω/∂t there."""
    u_all, v_all = vel[..., 0], vel[..., 1]
    T = u_all.shape[2]
    om = np.stack([ops.partial(v_all[..., t], 0, 1) - ops.partial(u_all[..., t], 1, 1)
                   for t in range(T)], -1)
    w = om[..., tidx]
    f = {
        "u": u_all[..., tidx], "v": v_all[..., tidx], "omega": w,
        "omega_t": (om[..., tidx + 1] - om[..., tidx - 1]) / (2 * dt),
    }
    for name, (ox, oy) in {
        "domega/dx": (1, 0), "domega/dy": (0, 1),
        "d2omega/dx2": (2, 0), "d2omega/dxdy": (1, 1), "d2omega/dy2": (0, 2),
        "d3omega/dx3": (3, 0), "d3omega/dx2dy": (2, 1), "d3omega/dxdy2": (1, 2),
        "d3omega/dy3": (0, 3),
    }.items():
        g = w
        for ax, order in ((0, ox), (1, oy)):
            # FD operators only go to 2nd order: compose 2 + 1 for 3rd order
            while order:
                step = min(order, 2)
                g = ops.partial(g, ax, step)
                order -= step
        f[name] = g
    return f


def _band(f, kc=None):
    """Project a (N, N, T) field onto |k_i| <= N/3 (kc=None) or |k| <= kc."""
    N = f.shape[0]
    k = np.fft.fftfreq(N, 1.0 / N)
    if kc is None:
        m = np.abs(k) <= N // 3
        mask = m[:, None] & m[None, :]
    else:
        mask = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2) <= kc
    F = np.fft.fft2(f, axes=(0, 1)) * mask[:, :, None]
    return np.fft.ifft2(F, axes=(0, 1)).real


def build_library(vel, dt, ops, n_sub, seed, big=True, band=False, t_stride=1):
    """Return theta (n_sub, K), target (n_sub,), names, sampled on random points.

    band=True projects every library column and the target onto the
    resolved band |k_i| <= N/3 (band=<int> onto |k| <= band) before sampling (columns are then built on
    the full grid, so ``t_stride`` subsamples time to bound memory).
    """
    T = vel.shape[2]
    rng = np.random.default_rng(seed)
    tidx = np.arange(1, T - 1, t_stride)
    kc = None if band is True else band
    if band:
        vel = np.stack([_band(vel[..., c], kc) for c in range(vel.shape[-1])], -1)
    f = _fields(vel, ops, dt, tidx)
    if band:
        shape = f["u"].shape
        idx = rng.choice(f["u"].size, size=min(n_sub, f["u"].size), replace=False)
        s = {k: v for k, v in f.items()}  # full fields; projected + sampled per column below
        take = lambda a: _band(a.reshape(shape), kc).reshape(-1)[idx]
        s["omega_t"] = take(s["omega_t"])
    else:
        flat = {k: v.reshape(-1) for k, v in f.items()}
        idx = rng.choice(flat["u"].size, size=min(n_sub, flat["u"].size), replace=False)
        s = {k: v[idx] for k, v in flat.items()}
        take = lambda a: a
    one = np.ones(idx.size)
    if band:
        full_one = np.ones(shape)

    if big:
        base = {"1": (full_one if band else one), "u": s["u"], "v": s["v"], "omega": s["omega"],
                "u^2": s["u"] ** 2, "u*v": s["u"] * s["v"], "v^2": s["v"] ** 2,
                "u*omega": s["u"] * s["omega"], "v*omega": s["v"] * s["omega"],
                "omega^2": s["omega"] ** 2}
        derivs = ["1", "domega/dx", "domega/dy", "d2omega/dx2", "d2omega/dxdy", "d2omega/dy2",
                  "d3omega/dx3", "d3omega/dx2dy", "d3omega/dxdy2", "d3omega/dy3"]
        cols, names = [], []
        for (bn, bv), dn in product(base.items(), derivs):
            name = dn if bn == "1" else (bn if dn == "1" else f"{bn}*{dn}")
            if band:
                bv_full = full_one if bn == "1" else bv
                dv_full = full_one if dn == "1" else s[dn]
                col = one if name == "1" else take(bv_full * dv_full)
            else:
                col = bv * (one if dn == "1" else s[dn])
            cols.append(col)
            names.append(name)
    else:
        names = ["1", "omega", "omega^2", "domega/dx", "domega/dy", "d2omega/dx2",
                 "d2omega/dxdy", "d2omega/dy2", "u*domega/dx", "v*domega/dy"]
        cols = [one] + [take(c) for c in (
                s["omega"], s["omega"] ** 2, s["domega/dx"], s["domega/dy"],
                s["d2omega/dx2"], s["d2omega/dxdy"], s["d2omega/dy2"],
                s["u"] * s["domega/dx"], s["v"] * s["domega/dy"])]
    return np.column_stack(cols), s["omega_t"], names


def score(xi, names, Re):
    gt = gt_coeffs(Re)
    act = {names[i] for i in np.flatnonzero(xi)}
    tp = len(act & set(gt))
    fp = len(act - set(gt))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / len(gt)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    errs = [abs(xi[names.index(k)] - v) / abs(v) for k, v in gt.items() if k in act]
    return dict(f1=f1, n_active=len(act), n_spurious=fp, n_missed=len(gt) - tp,
                max_err=float(max(errs)) if errs else float("nan"),
                spurious=sorted(act - set(gt)))


def run_stlsq(theta, target, names, threshold):
    disc = SINDyDiscoverer(threshold=threshold, max_iter=50, alpha=1e-6, normalize=False)
    pde = disc.discover_stlsq(theta, target, names, "omega")
    return pde.coefficients, pde


# ----------------------------------------------------------------------
# Automatic low-pass cutoff
# ----------------------------------------------------------------------


def auto_cutoff(vel, floor_factor=10.0):
    """Cutoff wavenumber where the shell-averaged spectrum meets the noise floor.

    The noise floor is the median power in the outer third of shells
    (white noise is flat in k).  Returns the first shell whose mean
    power drops below ``floor_factor`` × floor.
    """
    N = vel.shape[0]
    k = np.fft.fftfreq(N, 1.0 / N)
    K = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2).round().astype(int)
    P = np.zeros(K.max() + 1)
    cnt = np.bincount(K.ravel())
    for c in range(vel.shape[-1]):
        F = np.abs(np.fft.fft2(vel[..., c], axes=(0, 1))) ** 2
        P += np.bincount(K.ravel(), F.mean(-1).ravel()) / np.maximum(cnt, 1)
    kmax = N // 2
    floor = np.median(P[2 * kmax // 3: kmax])
    below = np.flatnonzero(P[1:kmax] < floor_factor * floor)
    return int(below[0]) if below.size else kmax


def lowpass(vel, kc):
    N = vel.shape[0]
    k = np.fft.fftfreq(N, 1.0 / N)
    mask = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2) <= kc
    F = np.fft.fft2(vel, axes=(0, 1))
    F *= mask[:, :, None, None]
    return np.fft.ifft2(F, axes=(0, 1)).real


# ----------------------------------------------------------------------
# Parts
# ----------------------------------------------------------------------


def load(Re):
    d = load_ground_truth(Path("data/synthetic") / f"re{Re}" / "ground_truth.npz")
    vel = np.stack(d["velocity_components"], -1)
    dt = float(d["time"][1] - d["time"][0])
    dx = float(d["domain_size"]) / vel.shape[0]
    return vel, dt, dx


def part_library(args):
    out = []
    for Re in [100, 500, 1000]:
        vel, dt, dx = load(Re)
        for deriv, big in [("fd", False), ("fd", True), ("spectral", False),
                           ("spectral", True), ("band", True)]:
            ops = FiniteDifferenceOperators(dx, dx) if deriv == "fd" else SpectralDerivatives(dx, dx)
            if True:
                t0 = time.time()
                th, tg, names = build_library(vel, dt, ops, args.n_sub, seed=0, big=big,
                                              band=deriv == "band",
                                              t_stride=4 if deriv == "band" and Re > 100 else 1)
                xi, pde = run_stlsq(th, tg, names, 0.5 / Re)
                r = dict(Re=Re, deriv=deriv, K=len(names), **score(xi, names, Re),
                         equation=pde.to_symbolic(), seconds=time.time() - t0)
                out.append(r)
                print(f"Re={Re:5d} {deriv:8s} K={r['K']:3d}  F1={r['f1']:.2f} "
                      f"spurious={r['n_spurious']} maxerr={r['max_err']:.4f}  {r['spurious'][:4]}")
    Path("results/stress_library.json").write_text(json.dumps(out, indent=2))


def part_noise(args):
    Re = 100
    vel, dt, dx = load(Re)
    out = []
    levels = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30]
    for noise in levels:
        for seed in range(args.seeds):
            rng = np.random.default_rng(1000 + seed)
            vn = vel + noise * vel.std() * rng.standard_normal(vel.shape) if noise else vel
            kc = auto_cutoff(vn)
            for method in ["fd", "spectral", "spectral+band"]:
                ops = FiniteDifferenceOperators(dx, dx) if method == "fd" else SpectralDerivatives(dx, dx)
                # the 100-term library is only run on the first 3 seeds (cost)
                for big in ([False, True] if seed < 3 else [False]):
                    # spectral+band: low-pass at the automatic cutoff and project
                    # library columns and target onto the same band
                    th, tg, names = build_library(vn, dt, ops, args.n_sub, seed=seed, big=big,
                                                  band=kc if method == "spectral+band" else False)
                    xi, _ = run_stlsq(th, tg, names, 0.5 / Re)
                    r = dict(noise=noise, seed=seed, method=method, K=len(names), kc=kc,
                             **score(xi, names, Re))
                    out.append(r)
            print(f"noise={noise:.2f} seed={seed} kc={kc}: " + "  ".join(
                f"{x['method']}/K{x['K']}:F1={x['f1']:.2f},err={x['max_err']:.3f}"
                for x in out if x["noise"] == noise and x["seed"] == seed), flush=True)
        Path("results/stress_noise.json").write_text(json.dumps(out, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["library", "noise"], required=True)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--n-sub", type=int, default=100_000)
    args = p.parse_args()
    {"library": part_library, "noise": part_noise}[args.part](args)


if __name__ == "__main__":
    main()
