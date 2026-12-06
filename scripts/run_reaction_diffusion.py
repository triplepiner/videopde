#!/usr/bin/env python
"""Standalone FitzHugh-Nagumo reaction-diffusion discovery script.

Generates synthetic 2-component FitzHugh-Nagumo data, discovers BOTH
equations from one shared 14-term library with STLSQ, and validates the
discovered system by forward-integrating it from the last training
snapshot over a held-out 20% of the trajectory.

Runs a small noise sweep and compares finite-difference vs spectral
spatial derivatives.

Usage:
    python scripts/run_reaction_diffusion.py
    python scripts/run_reaction_diffusion.py --noise 0 0.01 0.05
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from videopde.discovery.library_rd import (
    ReactionDiffusionLibrary,
    get_fitzhugh_nagumo_ground_truth,
)
from videopde.discovery.sindy import SINDyDiscoverer, subsample_data
from videopde.utils.reaction_diffusion_solver import ReactionDiffusionSolver
from videopde.utils.spectral_derivatives import SpectralDerivatives


# ----------------------------------------------------------------------
# Forward validation: integrate the discovered system
# ----------------------------------------------------------------------


def _reaction_from_coeffs(u, v, cmap: dict) -> np.ndarray:
    feats = {
        "1": np.ones_like(u), "u": u, "v": v, "u^2": u * u, "u*v": u * v,
        "v^2": v * v, "u^3": u**3, "u^2*v": u * u * v, "u*v^2": u * v * v,
        "v^3": v**3,
    }
    out = np.zeros_like(u)
    for name, c in cmap.items():
        if name in feats:
            out += c * feats[name]
    return out


def _forward(u0, v0, save_times, cmap_u, cmap_v, L, dt=0.01):
    """Strang-split forward integration with the discovered coefficients.

    Diffusion uses the mean of the discovered xx/yy coefficients (exact
    Fourier integrating factor); reaction uses RK4 on the discovered
    polynomial terms.
    """
    N = u0.shape[0]
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=1.0 / N) / L
    kx, ky = np.meshgrid(k, k, indexing="ij")
    ksq = kx**2 + ky**2
    Du = 0.5 * (cmap_u.get("d2u/dx2", 0.0) + cmap_u.get("d2u/dy2", 0.0))
    Dv = 0.5 * (cmap_v.get("d2v/dx2", 0.0) + cmap_v.get("d2v/dy2", 0.0))

    def diffuse(u, v, h):
        u = np.fft.ifft2(np.exp(-Du * ksq * h) * np.fft.fft2(u)).real
        v = np.fft.ifft2(np.exp(-Dv * ksq * h) * np.fft.fft2(v)).real
        return u, v

    def react(u, v):
        return _reaction_from_coeffs(u, v, cmap_u), _reaction_from_coeffs(u, v, cmap_v)

    u, v = u0.copy(), v0.copy()
    out_u = np.empty((N, N, save_times.size))
    out_v = np.empty_like(out_u)
    out_u[..., 0], out_v[..., 0] = u, v
    for i in range(1, save_times.size):
        t, target = save_times[i - 1], save_times[i]
        while t < target - 1e-12:
            h = min(dt, target - t)
            u, v = diffuse(u, v, h / 2)
            k1 = react(u, v)
            k2 = react(u + 0.5 * h * k1[0], v + 0.5 * h * k1[1])
            k3 = react(u + 0.5 * h * k2[0], v + 0.5 * h * k2[1])
            k4 = react(u + h * k3[0], v + h * k3[1])
            u = u + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            v = v + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            u, v = diffuse(u, v, h / 2)
            t += h
        out_u[..., i], out_v[..., i] = u, v
    return out_u, out_v


# ----------------------------------------------------------------------
# Discovery
# ----------------------------------------------------------------------


def _discover(data, deriv, threshold, n_sub, seed=0):
    if deriv == "spectral":
        x, y = data["coordinates"]
        ops = SpectralDerivatives(float(x[1] - x[0]), float(y[1] - y[0]))
    else:
        ops = None
    lib = ReactionDiffusionLibrary(deriv_operators=ops)
    theta, dudt, feat = lib.build(data)
    theta, dudt = subsample_data(theta, dudt, n_sub, seed=seed)
    disc = SINDyDiscoverer(threshold=threshold, alpha=0.0, max_iter=80,
                           normalize=False)
    pde_u = disc.discover_stlsq(theta, dudt[:, 0], feat, component_name="u")
    pde_v = disc.discover_stlsq(theta, dudt[:, 1], feat, component_name="v")
    return pde_u, pde_v, feat


def _cmap(pde, feat):
    return {feat[i]: float(pde.coefficients[i]) for i in pde.active_terms}


def _score(pde_u, pde_v, gt):
    cu = pde_u.compare_to_ground_truth(gt["u"])
    cv = pde_v.compare_to_ground_truth(gt["v"])
    tp = sum(len(set(g) & set(c)) for g, c in
             [(gt["u"], _names(pde_u)), (gt["v"], _names(pde_v))])
    n_disc = len(_names(pde_u)) + len(_names(pde_v))
    n_gt = len(gt["u"]) + len(gt["v"])
    prec = tp / n_disc if n_disc else 0.0
    rec = tp / n_gt
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    errs = list(cu["per_term_error"].values()) + list(cv["per_term_error"].values())
    return dict(f1=f1, precision=prec, recall=rec,
                f1_u=cu["f1"], f1_v=cv["f1"],
                max_coeff_error=max(errs) if errs else float("nan"),
                mean_coeff_error=float(np.mean(errs)) if errs else float("nan"))


def _names(pde):
    return {pde.feature_names[i] for i in pde.active_terms}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--N", type=int, default=64)
    p.add_argument("--T", type=float, default=30.0)
    p.add_argument("--snapshots", type=int, default=301)
    p.add_argument("--threshold", type=float, default=0.02)
    p.add_argument("--noise", nargs="+", type=float, default=[0.0, 0.01, 0.02, 0.05, 0.10])
    p.add_argument("--n-sub", type=int, default=200_000)
    p.add_argument("--output", default="results/reaction_diffusion_results.json")
    p.add_argument("--save-data", default="data/synthetic/fhn/ground_truth.npz")
    args = p.parse_args()

    solver = ReactionDiffusionSolver(N=args.N)
    data = solver.solve(T_final=args.T, N_snapshots=args.snapshots)
    gt = get_fitzhugh_nagumo_ground_truth()
    u_all, v_all = data["velocity_components"]
    t_all = data["time"]
    print(f"FHN data: {u_all.shape}, t∈[0,{t_all[-1]:.1f}], "
          f"u∈[{u_all.min():.2f},{u_all.max():.2f}]")
    Path(args.save_data).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.save_data, u=u_all.astype(np.float32),
                        v=v_all.astype(np.float32), t=t_all)

    rng = np.random.default_rng(0)
    results = {"params": data["params"], "N": args.N, "T": args.T,
               "snapshots": args.snapshots, "threshold": args.threshold,
               "runs": []}
    k = np.fft.fftfreq(args.N, d=1.0 / args.N)
    k_mag = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2)

    def lowpass(f, kc):
        F = np.fft.fft2(f, axes=(0, 1))
        F[k_mag > kc] = 0.0
        return np.fft.ifft2(F, axes=(0, 1)).real

    # (derivatives, denoiser): denoiser is "none", "gauss" (σ=1.5 cells), or
    # "lowpass" (sharp spectral cutoff at |k| ≤ 4)
    for deriv, smooth in [("fd", "none"), ("spectral", "none"),
                          ("spectral", "gauss"), ("spectral", "lowpass")]:
        for noise in args.noise:
            if noise > 0:
                su, sv = u_all.std(), v_all.std()
                u_n = u_all + noise * su * rng.standard_normal(u_all.shape)
                v_n = v_all + noise * sv * rng.standard_normal(v_all.shape)
            else:
                u_n, v_n = u_all, v_all
            if smooth == "lowpass":
                u_n, v_n = lowpass(u_n, 4), lowpass(v_n, 4)
            elif smooth == "gauss":
                sig = (1.5, 1.5, 1.0)
                u_n = gaussian_filter(u_n, sig, mode=("wrap", "wrap", "nearest"))
                v_n = gaussian_filter(v_n, sig, mode=("wrap", "wrap", "nearest"))
            dview = dict(data, velocity_components=[u_n, v_n])
            pde_u, pde_v, feat = _discover(dview, deriv, args.threshold, args.n_sub)
            sc = _score(pde_u, pde_v, gt)
            rec = dict(deriv=deriv, smooth=smooth, noise=noise, **sc,
                       eq_u=pde_u.to_symbolic(), eq_v=pde_v.to_symbolic(),
                       coeffs_u=_cmap(pde_u, feat), coeffs_v=_cmap(pde_v, feat),
                       r2_u=pde_u.r_squared, r2_v=pde_v.r_squared)
            print(f"[{deriv:8s} {smooth:7s} noise={noise:.2f}] F1={sc['f1']:.2f} "
                  f"maxerr={sc['max_coeff_error']:.3%}")
            print(f"    {pde_u.to_symbolic()}\n    {pde_v.to_symbolic()}")
            results["runs"].append(rec)

    # --- Forward validation (clean, spectral): fit on first 80%, predict rest ---
    n_tr = int(0.8 * args.snapshots)
    train = dict(data, velocity_components=[u_all[..., :n_tr], v_all[..., :n_tr]],
                 time=t_all[:n_tr])
    pde_u, pde_v, feat = _discover(train, "spectral", args.threshold, args.n_sub)
    save_t = t_all[n_tr - 1:]
    pu, pv = _forward(u_all[..., n_tr - 1], v_all[..., n_tr - 1], save_t,
                      _cmap(pde_u, feat), _cmap(pde_v, feat), solver.L)
    tu, tv = u_all[..., n_tr - 1:], v_all[..., n_tr - 1:]
    per_step = []
    for j in range(len(save_t)):
        e = np.sqrt(np.sum((pu[..., j] - tu[..., j])**2 + (pv[..., j] - tv[..., j])**2)
                    / (np.sum(tu[..., j]**2 + tv[..., j]**2) + 1e-12))
        per_step.append(float(e))
    corr = float(np.corrcoef(np.concatenate([pu.ravel(), pv.ravel()]),
                             np.concatenate([tu.ravel(), tv.ravel()]))[0, 1])
    results["forward"] = dict(n_train=n_tr, t_start=float(save_t[0]),
                              t_end=float(save_t[-1]),
                              f1=_score(pde_u, pde_v, gt)["f1"],
                              rel_l2_final=per_step[-1], rel_l2_per_step=per_step,
                              times=save_t.tolist(), correlation=corr)
    print(f"[forward] train {n_tr}/{args.snapshots}, horizon "
          f"{save_t[-1]-save_t[0]:.1f}: rel L2 final={per_step[-1]:.2e}, corr={corr:.6f}")

    out = Path(args.output)
    out.write_text(json.dumps(results, indent=2))
    print(f"→ wrote {out}")


if __name__ == "__main__":
    main()
