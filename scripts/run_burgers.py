#!/usr/bin/env python
"""Standalone Burgers equation discovery script.

Generates synthetic 1D viscous Burgers data at multiple viscosities,
runs STLSQ SINDy on a minimal 8-term library, prints discovered
equations + F1, and runs a forward-validation holdout: discover on the
first 80% of timesteps, then advance the spectral solver from the last
training snapshot using the discovered coefficients and compare against
the held-out 20%.

This script touches no existing files.  All Burgers-specific code lives
in:
    videopde/utils/burgers_solver.py
    videopde/discovery/library_burgers.py
    scripts/run_burgers.py

Per-ν data generation is tuned so the dynamics stay smooth on the
training horizon (no fully developed shocks).  At very low viscosity
this requires shorter physical time and higher spatial resolution —
otherwise the d²u/dx² term, which scales with ν, gets buried under the
much larger advection term and SINDy cannot identify it cleanly.

Usage:
    python scripts/run_burgers.py
    python scripts/run_burgers.py --nu 0.1 0.01 0.001
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from videopde.discovery.library_burgers import (
    BURGERS_FEATURE_NAMES,
    BurgersLibrary,
    get_burgers_ground_truth,
)
from videopde.discovery.sindy import SINDyDiscoverer
from videopde.utils.burgers_solver import SpectralBurgersSolver


# ----------------------------------------------------------------------
# Per-ν configuration
# ----------------------------------------------------------------------


def _config_for_nu(nu: float) -> dict:
    """Pre-shock data settings + STLSQ threshold tuned to ν.

    The Burgers shock formation time for the multimode IC is ≈0.35 s; we
    stop well before that for small ν to keep the d²u/dx² signal clean.

    Higher resolution is required at lower ν so the FD second derivative
    resolves the (thinner) boundary layers.
    """
    if nu >= 0.05:
        return dict(N=256, T_final=2.0, threshold=0.05)
    if nu >= 0.005:
        return dict(N=256, T_final=0.3, threshold=0.005)
    # ν < 5e-3 — high-resolution, short horizon
    return dict(N=512, T_final=0.2, threshold=5e-4)


# ----------------------------------------------------------------------
# Forward validation: integrate discovered RHS spectrally
# ----------------------------------------------------------------------


def _build_wavenumbers(N: int, L: float) -> np.ndarray:
    k_int = np.fft.fftfreq(N, d=1.0 / N)
    return 2.0 * np.pi * k_int / L


def _discovered_rhs(
    u: np.ndarray,
    k: np.ndarray,
    coeffs: np.ndarray,
    feature_names: list[str],
) -> np.ndarray:
    """Evaluate the discovered RHS in physical space via spectral derivatives."""
    u_hat = np.fft.fft(u)
    u_x = np.fft.ifft(1j * k * u_hat).real
    u_xx = np.fft.ifft(-(k**2) * u_hat).real

    cmap = dict(zip(feature_names, coeffs))
    rhs = np.zeros_like(u)
    rhs += cmap.get("1", 0.0) * np.ones_like(u)
    rhs += cmap.get("u", 0.0) * u
    rhs += cmap.get("u^2", 0.0) * (u * u)
    rhs += cmap.get("u^3", 0.0) * (u * u * u)
    rhs += cmap.get("du/dx", 0.0) * u_x
    rhs += cmap.get("d2u/dx2", 0.0) * u_xx
    rhs += cmap.get("u*du/dx", 0.0) * (u * u_x)
    rhs += cmap.get("u^2*du/dx", 0.0) * (u * u * u_x)
    return rhs


def _rk4_forward(
    u0: np.ndarray,
    save_times: np.ndarray,
    coeffs: np.ndarray,
    feature_names: list[str],
    L: float,
    nu_for_cfl: float,
    cfl_target: float = 0.4,
) -> np.ndarray:
    """RK4 forward integration of the discovered RHS with sub-stepping.

    The discovered Laplacian coefficient ≈ ν imposes a diffusive
    stability cap ``dt · ν · k²_max ≲ 2.8``; the snapshot dt is far too
    large for that, so we substep adaptively between save times.

    Args:
        u0: (N,) initial state.
        save_times: (T,) target output times (must include 0 at index 0).
        coeffs, feature_names: discovered SINDy coefficients.
        L: physical domain length.
        nu_for_cfl: ν used to compute the diffusive cap.

    Returns:
        (N, T) array of predicted states at ``save_times``.
    """
    N = u0.size
    k = _build_wavenumbers(N, L)
    dx = L / N
    k_sq_max = float((k**2).max())
    dt_diff_cap = 2.5 / (nu_for_cfl * k_sq_max + 1e-12)

    out = np.empty((N, save_times.size))
    out[:, 0] = u0
    u = u0.copy()

    for i in range(1, save_times.size):
        target = save_times[i]
        t = save_times[i - 1]
        while t < target - 1e-14:
            U_max = float(np.abs(u).max())
            dt_cfl = cfl_target * dx / max(U_max, 1e-12)
            dt = min(dt_cfl, dt_diff_cap, target - t)
            k1 = _discovered_rhs(u, k, coeffs, feature_names)
            k2 = _discovered_rhs(u + 0.5 * dt * k1, k, coeffs, feature_names)
            k3 = _discovered_rhs(u + 0.5 * dt * k2, k, coeffs, feature_names)
            k4 = _discovered_rhs(u + dt * k3, k, coeffs, feature_names)
            u = u + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            t += dt
        out[:, i] = u
    return out


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------


def run_single(nu: float, n_snap: int, verbose: bool) -> dict:
    cfg = _config_for_nu(nu)
    N = cfg["N"]
    T_final = cfg["T_final"]
    threshold = cfg["threshold"]

    print(f"\n{'=' * 72}")
    print(f"  Burgers @ ν = {nu:.5g}  (Re = {1.0 / nu:.1f})   N={N}  T={T_final}")
    print(f"{'=' * 72}")

    # --- 1. Generate data ---
    solver = SpectralBurgersSolver(nu=nu, N=N)
    data = solver.solve(T_final=T_final, N_snapshots=n_snap, verbose=verbose)
    L = solver.L
    print(
        f"  Solver: dx={solver.dx:.4f}, snapshots={n_snap},"
        f" RK4 steps={data['diagnostics']['total_steps']},"
        f" |u|_max@final={np.abs(data['velocity_components'][0][:,-1]).max():.3f}"
    )

    # --- 2. Build library + run SINDy ---
    lib = BurgersLibrary()
    theta, dudt, feat = lib.build(data)
    print(f"  Library: {theta.shape[0]} samples × {theta.shape[1]} terms")
    print(f"  STLSQ threshold = {threshold:.5g}  (no ridge, no normalization)")

    discoverer = SINDyDiscoverer(
        threshold=threshold,
        alpha=0.0,
        max_iter=80,
        normalize=False,
    )
    pde = discoverer.discover_stlsq(theta, dudt, feat, component_name="u")
    print(f"  Discovered:    {pde.to_symbolic()}")
    print(f"  R² = {pde.r_squared:.6f}")

    # --- 3. Compare to ground truth ---
    gt = get_burgers_ground_truth(nu)
    cmp = pde.compare_to_ground_truth(gt)
    max_err = (
        max(cmp["per_term_error"].values()) if cmp["per_term_error"] else float("nan")
    )
    print(f"  GT terms:      u*du/dx → -1.0,  d2u/dx2 → {nu:.4f}")
    print(
        f"  Precision={cmp['precision']:.2f}  Recall={cmp['recall']:.2f}"
        f"  F1={cmp['f1']:.2f}  max coeff err = {max_err:.4%}"
    )
    if cmp["false_positives"]:
        print(f"  Spurious terms: {cmp['false_positives']}")
    if cmp["false_negatives"]:
        print(f"  Missed terms:   {cmp['false_negatives']}")

    # --- 4. Forward validation (80/20 holdout) ---
    n_train = max(int(0.8 * n_snap), 3)
    if n_train + 2 >= n_snap:
        n_train = n_snap - 2
    train_view = {
        "velocity": data["velocity"][:, :n_train, :],
        "coordinates": data["coordinates"],
        "time": data["time"][:n_train],
    }
    theta_tr, dudt_tr, feat_tr = lib.build(train_view)
    pde_tr = discoverer.discover_stlsq(theta_tr, dudt_tr, feat_tr, component_name="u")
    cmp_tr = pde_tr.compare_to_ground_truth(gt)
    print(
        f"  [Holdout] re-fit on first {n_train}/{n_snap} snapshots"
        f"  →  F1 = {cmp_tr['f1']:.2f}"
    )

    # Forward-integrate discovered RHS from the last training snapshot
    u0_hold = data["velocity"][:, n_train - 1, 0]
    save_times = data["time"][n_train - 1 : n_snap]  # includes the t0
    pred = _rk4_forward(
        u0_hold,
        save_times=save_times,
        coeffs=pde_tr.coefficients,
        feature_names=feat_tr,
        L=L,
        nu_for_cfl=max(nu, abs(pde_tr.coefficients[feat_tr.index("d2u/dx2")])
                       if "d2u/dx2" in feat_tr
                       and feat_tr.index("d2u/dx2") in pde_tr.active_terms
                       else nu),
    )  # (N, n_pred)
    truth = data["velocity"][:, n_train - 1 : n_snap, 0]  # (N, n_pred)

    err = pred - truth
    rel_l2 = float(np.linalg.norm(err) / (np.linalg.norm(truth) + 1e-12))
    corr = float(np.corrcoef(pred.ravel(), truth.ravel())[0, 1])
    print(
        f"  Forward pred over {pred.shape[1] - 1} unseen steps:"
        f"  rel L2 = {rel_l2:.4e}   corr = {corr:.6f}"
    )

    return {
        "nu": nu,
        "Re": 1.0 / nu,
        "N": N,
        "T_final": T_final,
        "n_snapshots": n_snap,
        "threshold": threshold,
        "discovered_equation": pde.to_symbolic(),
        "coefficients": {
            feat[i]: float(pde.coefficients[i]) for i in pde.active_terms
        },
        "f1": cmp["f1"],
        "precision": cmp["precision"],
        "recall": cmp["recall"],
        "max_coeff_error": max_err,
        "r_squared": pde.r_squared,
        "holdout_f1": cmp_tr["f1"],
        "forward_rel_l2": rel_l2,
        "forward_correlation": corr,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--nu", nargs="+", type=float, default=[0.1, 0.01, 0.001])
    p.add_argument("--snapshots", type=int, default=200)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--output", default="results/burgers_results.json")
    args = p.parse_args()

    all_results: list[dict] = []
    for nu in args.nu:
        all_results.append(
            run_single(nu=nu, n_snap=args.snapshots, verbose=args.verbose)
        )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(all_results, indent=2))

    print(f"\n{'=' * 72}")
    print("  Burgers summary")
    print(f"{'=' * 72}")
    print(
        f"  {'ν':>10}  {'F1':>6}  {'max err':>10}  {'fwd rel L2':>12}  {'corr':>10}"
    )
    for r in all_results:
        print(
            f"  {r['nu']:>10.5g}  {r['f1']:>6.2f}  {r['max_coeff_error']:>10.4%}"
            f"  {r['forward_rel_l2']:>12.4e}  {r['forward_correlation']:>10.6f}"
        )
    print(f"\n  → wrote {out}")


if __name__ == "__main__":
    main()
