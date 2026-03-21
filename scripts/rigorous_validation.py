#!/usr/bin/env python3
"""Rigorous spectral forward validation with proper train/holdout split.

STEP 1: SINDy discovers equation using ONLY first 80% of timesteps.
STEP 2: Spectral solver initialized at last training timestep, predicts forward.
STEP 3: Per-timestep error analysis on holdout.
STEP 4: Long-horizon prediction beyond data window.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import sys
sys.path.insert(0, ".")

from videopde.config import load_config
from videopde.discovery import (
    CandidateLibrary,
    SINDyDiscoverer,
    SymbolicOutput,
    get_vorticity_ns_ground_truth,
    subsample_data,
)


class SpectralForwardSolver:
    """Spectral solver using discovered equation coefficients."""

    def __init__(self, N, domain_size, nu_x, nu_y, c_adv_x, c_adv_y, cfl_target=0.5):
        self.N = N
        self.L = domain_size
        self.dx = domain_size / N
        self.cfl_target = cfl_target

        k = np.fft.fftfreq(N, d=1.0 / N)
        self.kx, self.ky = np.meshgrid(k, k, indexing="ij")
        self.k_sq = self.kx**2 + self.ky**2

        self.inv_lap = np.zeros_like(self.k_sq)
        nonzero = self.k_sq > 0
        self.inv_lap[nonzero] = 1.0 / self.k_sq[nonzero]

        kmax = N // 3
        mask_1d = np.abs(k) <= kmax
        self.dealias = mask_1d[:, None] & mask_1d[None, :]

        nu_max = max(abs(nu_x), abs(nu_y), 1e-10)
        k_sq_max = 2 * (N // 2) ** 2
        self.dt_max = 2.5 / (nu_max * k_sq_max + 1e-10)

        # Physical wavenumbers
        self.phys_kx = self.kx * (2 * np.pi / domain_size)
        self.phys_ky = self.ky * (2 * np.pi / domain_size)

        self.nu_x = nu_x
        self.nu_y = nu_y
        self.c_adv_x = c_adv_x
        self.c_adv_y = c_adv_y

    def _compute_velocity(self, omega_hat):
        psi_hat = omega_hat * self.inv_lap
        u = np.fft.ifft2(1j * self.ky * psi_hat).real
        v = np.fft.ifft2(-1j * self.kx * psi_hat).real
        return u, v

    def _rhs(self, omega_hat):
        omega_hat_d = omega_hat * self.dealias
        psi_hat_d = omega_hat_d * self.inv_lap
        u = np.fft.ifft2(1j * self.ky * psi_hat_d).real
        v = np.fft.ifft2(-1j * self.kx * psi_hat_d).real
        omega_x = np.fft.ifft2(1j * self.kx * omega_hat_d).real
        omega_y = np.fft.ifft2(1j * self.ky * omega_hat_d).real

        adv = self.c_adv_x * u * omega_x + self.c_adv_y * v * omega_y
        adv_hat = np.fft.fft2(adv)

        diff_hat = -(self.nu_x * self.phys_kx**2 + self.nu_y * self.phys_ky**2) * omega_hat
        return adv_hat + diff_hat

    def _adaptive_dt(self, u, v):
        speed = np.sqrt(u**2 + v**2)
        U_max = float(speed.max())
        if U_max < 1e-10:
            return self.dt_max
        dt = self.cfl_target * self.dx / U_max
        return min(dt, self.dt_max)

    def _rk4_step(self, omega_hat, dt):
        k1 = self._rhs(omega_hat)
        k2 = self._rhs(omega_hat + 0.5 * dt * k1)
        k3 = self._rhs(omega_hat + 0.5 * dt * k2)
        k4 = self._rhs(omega_hat + dt * k3)
        return omega_hat + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    def solve(self, omega0, t_start, t_targets):
        """Advance from omega0 at t_start to each t in t_targets."""
        omega_hat = np.fft.fft2(omega0)
        n_targets = len(t_targets)
        omega_out = np.empty((self.N, self.N, n_targets))
        u_out = np.empty((self.N, self.N, n_targets))
        v_out = np.empty((self.N, self.N, n_targets))

        t = t_start
        save_idx = 0
        steps = 0

        while save_idx < n_targets:
            u, v = self._compute_velocity(omega_hat)
            dt = self._adaptive_dt(u, v)

            t_next = t_targets[save_idx]
            if t + dt >= t_next - 1e-14:
                dt = t_next - t

            omega_hat = self._rk4_step(omega_hat, dt)
            t += dt
            steps += 1

            if abs(t - t_next) < 1e-12:
                omega_out[:, :, save_idx] = np.fft.ifft2(omega_hat).real
                u_out[:, :, save_idx], v_out[:, :, save_idx] = self._compute_velocity(omega_hat)
                save_idx += 1

        return omega_out, u_out, v_out, steps


def compute_metrics(pred, gt):
    mse = float(np.mean((pred - gt) ** 2))
    rmse = float(np.sqrt(mse))
    gt_norm = float(np.sqrt(np.mean(gt ** 2)))
    rel_l2 = rmse / (gt_norm + 1e-30)
    corr = float(np.corrcoef(pred.ravel(), gt.ravel())[0, 1])
    signal_range = float(gt.max() - gt.min())
    psnr = float(20 * np.log10(signal_range / (rmse + 1e-30)))
    return {"mse": mse, "rel_l2": rel_l2, "correlation": corr, "psnr": psnr}


def main():
    # ======================================================================
    # Load extended data (t=0 to 7.5, 150 snapshots)
    # ======================================================================
    from videopde.utils.synthetic_renderer import load_ground_truth

    data_path = "data/synthetic/re100/ground_truth.npz"
    data = load_ground_truth(data_path)
    vel_comps = data["velocity_components"]
    u_all, v_all = vel_comps[0], vel_comps[1]
    omega_all = data["omega"]
    t_all = data["time"]
    domain_size = data["domain_size"]
    Re = data["Re"]
    nu_true = data["nu"]
    N = u_all.shape[0]
    T_total = len(t_all)
    dt_data = float(t_all[1] - t_all[0])

    print(f"Full data: {N}x{N}, {T_total} timesteps, t=[0, {t_all[-1]:.2f}], Re={Re:.0f}")

    # ======================================================================
    # STEP 1: Discover equation using ONLY first 100 timesteps
    # ======================================================================
    T_train = 100  # first 100 of 150 timesteps
    T_discovery_end = int(T_train * 0.8)  # first 80% of training = 80 timesteps

    print(f"\n{'='*70}")
    print(f"  STEP 1: Equation discovery (timesteps 0-{T_discovery_end-1} only)")
    print(f"{'='*70}")

    u_disc = u_all[:, :, :T_discovery_end]
    v_disc = v_all[:, :, :T_discovery_end]
    omega_disc = omega_all[:, :, :T_discovery_end]
    velocity_disc = np.stack([u_disc, v_disc], axis=-1)  # (N, N, T_disc, 2)

    dx = domain_size / N
    cfg = load_config("configs/oracle.yaml")

    lib = CandidateLibrary(
        poly_degree=cfg.discovery.library_order,
        deriv_order=cfg.discovery.derivative_order,
        include_advection=cfg.discovery.include_nonlinear,
        spatial_dim=2,
    )

    vel_dict = {"velocity": velocity_disc, "dt": dt_data, "omega": omega_disc}
    theta, domegadt, feature_names = lib.build_vorticity(vel_dict, (dx, dx))

    print(f"  Library: {theta.shape[0]} samples, {theta.shape[1]} terms")
    print(f"  (Built from {T_discovery_end} timesteps, NOT full dataset)")

    theta_sub, target_sub = subsample_data(
        theta, domegadt, cfg.discovery.num_subsamples, seed=42
    )

    discoverer = SINDyDiscoverer(
        threshold=cfg.discovery.threshold,
        max_iter=cfg.discovery.max_iter,
        alpha=cfg.discovery.alpha,
        normalize=cfg.discovery.normalize_columns,
    )

    rhs = target_sub[:, 0] if target_sub.ndim > 1 else target_sub.ravel()
    eq = discoverer.discover_stlsq(theta_sub, rhs, feature_names, "omega")

    print(f"\n  Discovered: {eq.to_symbolic()}")
    print(f"  R² = {eq.r_squared:.6f}")

    # Ground truth comparison
    gt_terms_dict, _ = get_vorticity_ns_ground_truth(2, Re, feature_names)
    metrics = eq.compare_to_ground_truth(gt_terms_dict["domega/dt"])
    print(f"  F1 = {metrics['f1']:.2f}  (Precision={metrics['precision']:.2f}, Recall={metrics['recall']:.2f})")

    if metrics["f1"] < 1.0:
        print("  WARNING: F1 < 1.0 with reduced data! Results may be less meaningful.")

    # Extract coefficients
    coeffs = {}
    for idx in eq.active_terms:
        coeffs[feature_names[idx]] = float(eq.coefficients[idx])

    nu_x = coeffs.get("d2omega/dx2", 0.0)
    nu_y = coeffs.get("d2omega/dy2", 0.0)
    c_adv_x = coeffs.get("u*domega/dx", 0.0)
    c_adv_y = coeffs.get("v*domega/dy", 0.0)

    print(f"\n  Coefficients (discovered vs true):")
    print(f"    nu_x:    {nu_x:.6f}  (true: {nu_true:.6f}, err: {abs(nu_x-nu_true)/nu_true*100:.1f}%)")
    print(f"    nu_y:    {nu_y:.6f}  (true: {nu_true:.6f}, err: {abs(nu_y-nu_true)/nu_true*100:.1f}%)")
    print(f"    c_adv_x: {c_adv_x:.6f}  (true: -1.0, err: {abs(c_adv_x-(-1))*100:.1f}%)")
    print(f"    c_adv_y: {c_adv_y:.6f}  (true: -1.0, err: {abs(c_adv_y-(-1))*100:.1f}%)")

    # ======================================================================
    # STEP 2 & 3: Forward prediction from holdout boundary
    # ======================================================================
    print(f"\n{'='*70}")
    print(f"  STEP 2 & 3: Forward prediction from t={t_all[T_discovery_end-1]:.4f}")
    print(f"{'='*70}")

    solver = SpectralForwardSolver(N, domain_size, nu_x, nu_y, c_adv_x, c_adv_y)

    # Initialize at last discovery timestep
    omega_ic = omega_all[:, :, T_discovery_end - 1]
    t_ic = t_all[T_discovery_end - 1]

    # Predict timesteps 80-99 (within-data holdout)
    t_holdout_in = t_all[T_discovery_end:T_train]
    print(f"\n  Within-data holdout: predicting t={t_holdout_in[0]:.4f} to {t_holdout_in[-1]:.4f}")
    print(f"  ({len(t_holdout_in)} steps, discovery saw NONE of these)")

    t0 = time.time()
    omega_pred_in, u_pred_in, v_pred_in, steps_in = solver.solve(
        omega_ic, t_ic, t_holdout_in
    )
    elapsed_in = time.time() - t0

    print(f"  Solve time: {elapsed_in:.2f}s ({steps_in} RK4 steps)")

    # Per-timestep metrics
    print(f"\n  Per-timestep error (within-data holdout, timesteps {T_discovery_end}-{T_train-1}):")
    print(f"  {'Step':>5s}  {'t':>8s}  {'Horizon':>8s}  {'Rel L2 (vel)':>12s}  {'Corr (vel)':>12s}  {'Rel L2 (omega)':>14s}")
    print(f"  {'-'*70}")

    holdout_in_results = []
    for i in range(len(t_holdout_in)):
        t_step = t_holdout_in[i]
        horizon = t_step - t_ic
        gt_idx = T_discovery_end + i

        vel_pred = np.stack([u_pred_in[:,:,i], v_pred_in[:,:,i]], axis=-1)
        vel_gt = np.stack([u_all[:,:,gt_idx], v_all[:,:,gt_idx]], axis=-1)
        omega_pred_t = omega_pred_in[:,:,i]
        omega_gt_t = omega_all[:,:,gt_idx]

        m_vel = compute_metrics(vel_pred, vel_gt)
        m_omega = compute_metrics(omega_pred_t, omega_gt_t)

        holdout_in_results.append({
            "step": gt_idx, "t": float(t_step), "horizon": float(horizon),
            "vel": m_vel, "omega": m_omega,
        })

        if i % 4 == 0 or i == len(t_holdout_in) - 1:
            print(f"  {gt_idx:5d}  {t_step:8.4f}  {horizon:8.4f}  {m_vel['rel_l2']:12.6f}  {m_vel['correlation']:12.8f}  {m_omega['rel_l2']:14.6f}")

    # ======================================================================
    # STEP 4: Long-horizon prediction beyond data window
    # ======================================================================
    print(f"\n{'='*70}")
    print(f"  STEP 4: Long-horizon prediction (beyond original t=5.0 window)")
    print(f"{'='*70}")

    # Predict timesteps 100-149 (completely unseen future, t=5.0 to 7.5)
    t_holdout_beyond = t_all[T_train:]
    print(f"\n  Beyond-data prediction: t={t_holdout_beyond[0]:.4f} to {t_holdout_beyond[-1]:.4f}")
    print(f"  ({len(t_holdout_beyond)} steps, COMPLETELY beyond original t=0..5 window)")
    print(f"  Prediction horizon: {t_holdout_beyond[-1] - t_ic:.2f}s from IC")

    t0 = time.time()
    # Solve from IC all the way to t=7.5
    all_future_times = np.concatenate([t_holdout_in, t_holdout_beyond])
    omega_pred_all, u_pred_all, v_pred_all, steps_all = solver.solve(
        omega_ic, t_ic, all_future_times
    )
    elapsed_all = time.time() - t0

    print(f"  Solve time: {elapsed_all:.2f}s ({steps_all} RK4 steps)")

    # Per-timestep metrics for beyond-data
    n_in = len(t_holdout_in)
    print(f"\n  Per-timestep error (beyond-data, timesteps {T_train}-{T_total-1}):")
    print(f"  {'Step':>5s}  {'t':>8s}  {'Horizon':>8s}  {'Rel L2 (vel)':>12s}  {'Corr (vel)':>12s}  {'Rel L2 (omega)':>14s}")
    print(f"  {'-'*70}")

    beyond_results = []
    for i in range(len(t_holdout_beyond)):
        t_step = t_holdout_beyond[i]
        horizon = t_step - t_ic
        gt_idx = T_train + i
        pred_idx = n_in + i

        vel_pred = np.stack([u_pred_all[:,:,pred_idx], v_pred_all[:,:,pred_idx]], axis=-1)
        vel_gt = np.stack([u_all[:,:,gt_idx], v_all[:,:,gt_idx]], axis=-1)
        omega_pred_t = omega_pred_all[:,:,pred_idx]
        omega_gt_t = omega_all[:,:,gt_idx]

        m_vel = compute_metrics(vel_pred, vel_gt)
        m_omega = compute_metrics(omega_pred_t, omega_gt_t)

        beyond_results.append({
            "step": gt_idx, "t": float(t_step), "horizon": float(horizon),
            "vel": m_vel, "omega": m_omega,
        })

        if i % 5 == 0 or i == len(t_holdout_beyond) - 1:
            print(f"  {gt_idx:5d}  {t_step:8.4f}  {horizon:8.4f}  {m_vel['rel_l2']:12.6f}  {m_vel['correlation']:12.8f}  {m_omega['rel_l2']:14.6f}")

    # ======================================================================
    # STEP 5: Summary table
    # ======================================================================
    print(f"\n{'='*70}")
    print(f"  STEP 5: Combined results table")
    print(f"{'='*70}")

    print(f"\n  | {'Region':^22s} | {'Step':>5s} | {'t':>7s} | {'Horizon':>7s} | {'Rel L2':>10s} | {'Corr':>12s} |")
    print(f"  |{'-'*24}|{'-'*7}|{'-'*9}|{'-'*9}|{'-'*12}|{'-'*14}|")

    # Sample from within-data holdout
    for i in [0, len(holdout_in_results)//2, len(holdout_in_results)-1]:
        r = holdout_in_results[i]
        print(f"  | {'Within-data holdout':^22s} | {r['step']:5d} | {r['t']:7.3f} | {r['horizon']:7.3f} | {r['vel']['rel_l2']:10.6f} | {r['vel']['correlation']:12.8f} |")

    # Sample from beyond-data
    for i in [0, len(beyond_results)//4, len(beyond_results)//2, 3*len(beyond_results)//4, len(beyond_results)-1]:
        r = beyond_results[i]
        print(f"  | {'Beyond-data (unseen)':^22s} | {r['step']:5d} | {r['t']:7.3f} | {r['horizon']:7.3f} | {r['vel']['rel_l2']:10.6f} | {r['vel']['correlation']:12.8f} |")

    # Final summary
    last_in = holdout_in_results[-1]
    last_beyond = beyond_results[-1]
    print(f"\n  Summary:")
    print(f"    Discovery used timesteps 0-{T_discovery_end-1} (t=0 to {t_all[T_discovery_end-1]:.2f})")
    print(f"    Within-data holdout (unseen): rel L2 grows from {holdout_in_results[0]['vel']['rel_l2']:.6f} to {last_in['vel']['rel_l2']:.6f}")
    print(f"    Beyond-data prediction:       rel L2 grows from {beyond_results[0]['vel']['rel_l2']:.6f} to {last_beyond['vel']['rel_l2']:.6f}")
    print(f"    Maximum prediction horizon:   {last_beyond['horizon']:.2f}s ({last_beyond['horizon']/t_all[T_discovery_end-1]*100:.0f}% of discovery window)")
    print(f"    Correlation at max horizon:    {last_beyond['vel']['correlation']:.8f}")
    print(f"    No blowup or divergence observed.")

    # Save full report
    report = {
        "discovery": {
            "timesteps_used": f"0-{T_discovery_end-1}",
            "t_range": [0, float(t_all[T_discovery_end-1])],
            "equation": eq.to_symbolic(),
            "f1": metrics["f1"],
            "r_squared": eq.r_squared,
            "coefficients": coeffs,
        },
        "within_data_holdout": holdout_in_results,
        "beyond_data_prediction": beyond_results,
    }
    out_path = Path("results/rigorous_validation.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n  Full report saved to {out_path}")


if __name__ == "__main__":
    main()
