#!/usr/bin/env python3
"""Spectral forward validation of discovered equations.

Takes discovered PDE coefficients, uses a spectral solver to advance
the vorticity field forward in time, and compares against ground truth.

This is more direct than PINN: if the discovered equation is correct,
a spectral solver initialized from GT data should reproduce the dynamics.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


class SpectralForwardSolver:
    """Solve discovered vorticity equation spectrally.

    domega/dt = nu_x * d2omega/dx2 + nu_y * d2omega/dy2
                + c_adv_x * u * domega/dx + c_adv_y * v * domega/dy

    Uses the same spectral method as the data generator (RK4 + FFT).
    """

    def __init__(
        self,
        N: int,
        domain_size: float,
        nu_x: float,
        nu_y: float,
        c_adv_x: float,
        c_adv_y: float,
        cfl_target: float = 0.5,
    ):
        self.N = N
        self.L = domain_size
        self.dx = domain_size / N
        self.nu_x = nu_x
        self.nu_y = nu_y
        self.c_adv_x = c_adv_x
        self.c_adv_y = c_adv_y
        self.cfl_target = cfl_target

        # Wavenumbers
        k = np.fft.fftfreq(N, d=1.0 / N)
        self.kx, self.ky = np.meshgrid(k, k, indexing="ij")
        self.k_sq = self.kx**2 + self.ky**2

        # Inverse Laplacian for streamfunction
        self.inv_lap = np.zeros_like(self.k_sq)
        nonzero = self.k_sq > 0
        self.inv_lap[nonzero] = 1.0 / self.k_sq[nonzero]

        # Dealiasing mask (2/3 rule)
        kmax = N // 3
        mask_1d = np.abs(k) <= kmax
        self.dealias = mask_1d[:, None] & mask_1d[None, :]

        # Diffusive stability limit
        nu_max = max(abs(nu_x), abs(nu_y), 1e-10)
        k_sq_max = 2 * (N // 2) ** 2
        self.dt_max = 2.5 / (nu_max * k_sq_max + 1e-10)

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

        # Advection using DISCOVERED coefficients
        nl = self.c_adv_x * u * omega_x + self.c_adv_y * v * omega_y
        nl_hat = np.fft.fft2(nl)

        # Anisotropic diffusion using DISCOVERED coefficients
        # nu_x * kx^2 + nu_y * ky^2 (in physical wavenumber space)
        phys_scale = (2 * np.pi / self.L) ** 2
        diff_hat = -(self.nu_x * self.kx**2 + self.nu_y * self.ky**2) * phys_scale * omega_hat

        return -nl_hat + diff_hat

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

    def solve(self, omega0, t_targets, verbose=False):
        """Advance omega0 to each time in t_targets.

        Args:
            omega0: (N, N) initial vorticity.
            t_targets: 1D array of target times (must be sorted, t_targets[0] > 0).
            verbose: Print progress.

        Returns:
            omega_pred: (N, N, len(t_targets)) predicted vorticity.
            u_pred, v_pred: (N, N, len(t_targets)) predicted velocity.
        """
        omega_hat = np.fft.fft2(omega0)
        n_targets = len(t_targets)
        omega_out = np.empty((self.N, self.N, n_targets))
        u_out = np.empty((self.N, self.N, n_targets))
        v_out = np.empty((self.N, self.N, n_targets))

        t = 0.0
        save_idx = 0

        while save_idx < n_targets:
            u, v = self._compute_velocity(omega_hat)
            dt = self._adaptive_dt(u, v)

            t_next = t_targets[save_idx]
            if t + dt >= t_next - 1e-14:
                dt = t_next - t

            omega_hat = self._rk4_step(omega_hat, dt)
            t += dt

            if abs(t - t_next) < 1e-12:
                omega_phys = np.fft.ifft2(omega_hat).real
                u, v = self._compute_velocity(omega_hat)
                omega_out[:, :, save_idx] = omega_phys
                u_out[:, :, save_idx] = u
                v_out[:, :, save_idx] = v
                if verbose and save_idx % 10 == 0:
                    print(f"    t={t:.4f}, |omega|_max={np.abs(omega_phys).max():.6f}")
                save_idx += 1

        return omega_out, u_out, v_out


def main():
    parser = argparse.ArgumentParser(description="Spectral forward validation")
    parser.add_argument("--data-dir", default="data/synthetic",
                        help="Path to synthetic data")
    parser.add_argument("--re", type=int, default=100, help="Reynolds number")
    parser.add_argument("--holdout-fraction", type=float, default=0.2,
                        help="Fraction of timesteps to hold out")
    parser.add_argument("--output-dir", default="results",
                        help="Output directory for report")
    args = parser.parse_args()

    # Load ground truth
    from videopde.utils.synthetic_renderer import load_ground_truth

    data = load_ground_truth(f"{args.data_dir}/re{args.re}/ground_truth.npz")
    vel_comps = data["velocity_components"]
    u_gt, v_gt = vel_comps[0], vel_comps[1]
    omega_gt = data["omega"]
    t = data["time"]
    domain_size = data["domain_size"]
    nu_true = data["nu"]
    N = u_gt.shape[0]
    T = len(t)

    # Load discovered equation
    eq_path = Path(f"outputs/oracle_re100/discovered_equations.json")
    if args.re == 500:
        eq_path = Path(f"outputs/synthetic_re500/discovered_equations.json")
    elif args.re == 1000:
        eq_path = Path(f"outputs/synthetic_re1000/discovered_equations.json")

    with open(eq_path) as f:
        eq_data = json.load(f)

    eq = eq_data[0]
    coeffs = eq["coefficients"]
    print(f"Discovered equation: {eq['symbolic']}")
    print(f"Coefficients: {coeffs}")

    nu_x = coeffs.get("d2omega/dx2", 0.0)
    nu_y = coeffs.get("d2omega/dy2", 0.0)
    c_adv_x = coeffs.get("u*domega/dx", 0.0)
    c_adv_y = coeffs.get("v*domega/dy", 0.0)

    # The discovered equation has: domega/dt = nu_x * d2omega/dx2 + ... + c_adv_x * u*domega/dx + ...
    # But the spectral solver's _rhs computes -nl_hat where nl = c_adv_x * u * omega_x + c_adv_y * v * omega_y
    # So we need to negate the advection coefficients for the solver sign convention
    # Actually no: the discovered equation is domega/dt = c * u*domega/dx where c ≈ -1
    # The solver computes rhs = -nl + diff where nl = c_adv_x * u * omega_x
    # So if c_adv_x = -1, then rhs = -(-1 * u * omega_x) + ... = u * omega_x + ...
    # But we want domega/dt = -u*domega/dx, so rhs = -u*domega/dx
    # With the solver: rhs = -(c_adv_x * u * omega_x) = -(-1 * u * omega_x) = u * omega_x
    # That's wrong sign! We need c_adv_x = +1 in the solver to get -u*domega/dx
    # Actually wait, let me re-read the _rhs:
    #   nl = c_adv_x * u * omega_x  (with c_adv_x = -1.0055)
    #   rhs = -nl_hat + diff_hat = -(-1.0055 * u * omega_x) + diff = +1.0055 * u * omega_x + diff
    # But we want domega/dt = -1.0055 * u * domega/dx, so we need rhs = -1.0055 * u * omega_x
    # So the sign is wrong! We should NOT negate in _rhs.
    # Let me fix: just pass coefficients directly and don't negate in _rhs.

    # Actually the convention is cleaner: the discovered equation says
    #   domega/dt = c1*d2omega/dx2 + c2*d2omega/dy2 + c3*u*domega/dx + c4*v*domega/dy
    # where c3 ≈ -1, c4 ≈ -1.
    # So rhs = c1*d2omega/dx2_hat + c2*d2omega/dy2_hat + c3*u*domega/dx + c4*v*domega/dy
    # I need to restructure the solver to directly compute this.

    print(f"\nUsing discovered coefficients:")
    print(f"  nu_x (d2omega/dx2):    {nu_x:.6f} (true: {nu_true:.6f})")
    print(f"  nu_y (d2omega/dy2):    {nu_y:.6f} (true: {nu_true:.6f})")
    print(f"  c_adv_x (u*domega/dx): {c_adv_x:.6f} (true: -1.0)")
    print(f"  c_adv_y (v*domega/dy): {c_adv_y:.6f} (true: -1.0)")

    # Split into train/holdout
    n_train = int(T * (1 - args.holdout_fraction))
    t_train = t[:n_train]
    t_holdout = t[n_train:]

    print(f"\nData: {N}x{N} grid, {T} timesteps, domain={domain_size:.4f}")
    print(f"Train: t=[0, {t_train[-1]:.4f}] ({n_train} steps)")
    print(f"Holdout: t=({t_train[-1]:.4f}, {t_holdout[-1]:.4f}] ({len(t_holdout)} steps)")

    # Create solver with discovered coefficients
    # We build _rhs directly using the coefficients
    solver = SpectralForwardSolver(
        N=N, domain_size=domain_size,
        nu_x=nu_x, nu_y=nu_y,
        c_adv_x=c_adv_x, c_adv_y=c_adv_y,
    )

    # Override _rhs to use correct sign convention
    orig_rhs = solver._rhs
    def correct_rhs(omega_hat):
        omega_hat_d = omega_hat * solver.dealias
        psi_hat_d = omega_hat_d * solver.inv_lap

        u = np.fft.ifft2(1j * solver.ky * psi_hat_d).real
        v = np.fft.ifft2(-1j * solver.kx * psi_hat_d).real
        omega_x = np.fft.ifft2(1j * solver.kx * omega_hat_d).real
        omega_y = np.fft.ifft2(1j * solver.ky * omega_hat_d).real

        # Advection: discovered coefficients applied directly
        adv = c_adv_x * u * omega_x + c_adv_y * v * omega_y
        adv_hat = np.fft.fft2(adv)

        # Diffusion in Fourier space with physical wavenumbers
        phys_kx = solver.kx * (2 * np.pi / solver.L)
        phys_ky = solver.ky * (2 * np.pi / solver.L)
        diff_hat = -(nu_x * phys_kx**2 + nu_y * phys_ky**2) * omega_hat

        return adv_hat + diff_hat

    solver._rhs = correct_rhs

    # Forward solve from t=0 to all target times
    omega0 = omega_gt[:, :, 0]
    all_times = t[1:]  # skip t=0

    print(f"\nRunning spectral forward solve...")
    t_start = time.time()
    omega_pred, u_pred, v_pred = solver.solve(omega0, all_times, verbose=True)
    elapsed = time.time() - t_start
    print(f"Solve time: {elapsed:.1f}s")

    # Evaluate on holdout timesteps
    holdout_indices = list(range(n_train - 1, T - 1))  # indices into pred arrays
    omega_pred_holdout = omega_pred[:, :, holdout_indices]
    omega_gt_holdout = omega_gt[:, :, n_train:]
    u_pred_holdout = u_pred[:, :, holdout_indices]
    v_pred_holdout = v_pred[:, :, holdout_indices]
    u_gt_holdout = u_gt[:, :, n_train:]
    v_gt_holdout = v_gt[:, :, n_train:]

    # Also evaluate on ALL timesteps (train + holdout)
    vel_pred_all = np.stack([u_pred, v_pred], axis=-1)  # (N,N,T-1,2)
    vel_gt_all = np.stack([u_gt[:,:,1:], v_gt[:,:,1:]], axis=-1)

    vel_pred_hold = np.stack([u_pred_holdout, v_pred_holdout], axis=-1)
    vel_gt_hold = np.stack([u_gt_holdout, v_gt_holdout], axis=-1)

    def compute_metrics(pred, gt, label):
        mse = np.mean((pred - gt) ** 2)
        rmse = np.sqrt(mse)
        gt_norm = np.sqrt(np.mean(gt ** 2))
        rel_l2 = np.sqrt(np.mean((pred - gt)**2)) / (gt_norm + 1e-30)

        pred_flat = pred.ravel()
        gt_flat = gt.ravel()
        corr = np.corrcoef(pred_flat, gt_flat)[0, 1]

        signal_range = gt.max() - gt.min()
        psnr = 20 * np.log10(signal_range / (rmse + 1e-30))

        print(f"\n  {label}:")
        print(f"    MSE:         {mse:.8f}")
        print(f"    RMSE:        {rmse:.8f}")
        print(f"    Relative L2: {rel_l2:.6f}")
        print(f"    Correlation: {corr:.6f}")
        print(f"    PSNR:        {psnr:.2f} dB")
        return {"mse": mse, "rmse": rmse, "relative_l2": rel_l2,
                "correlation": corr, "psnr": psnr}

    print(f"\n{'='*60}")
    print(f"  SPECTRAL FORWARD VALIDATION (Re={args.re})")
    print(f"{'='*60}")

    metrics_all_vel = compute_metrics(vel_pred_all, vel_gt_all, "All timesteps (velocity)")
    metrics_hold_vel = compute_metrics(vel_pred_hold, vel_gt_hold, "Holdout timesteps (velocity)")
    metrics_all_omega = compute_metrics(
        omega_pred, omega_gt[:,:,1:], "All timesteps (vorticity)")
    metrics_hold_omega = compute_metrics(
        omega_pred_holdout, omega_gt_holdout, "Holdout timesteps (vorticity)")

    # Per-timestep error
    print(f"\n  Per-timestep relative L2 error (velocity, holdout):")
    for i in range(min(len(t_holdout), 10)):
        idx = holdout_indices[i]
        pred_t = vel_pred_all[:,:,idx,:]
        gt_t = vel_gt_all[:,:,idx,:]
        rel_err = np.sqrt(np.mean((pred_t - gt_t)**2)) / (np.sqrt(np.mean(gt_t**2)) + 1e-30)
        print(f"    t={t_holdout[i]:.4f}: rel_L2={rel_err:.6f}")

    # Save report
    report = {
        "re": args.re,
        "discovered_equation": eq["symbolic"],
        "coefficients": coeffs,
        "grid": N,
        "n_train": n_train,
        "n_holdout": len(t_holdout),
        "solve_time_s": elapsed,
        "all_timesteps_velocity": metrics_all_vel,
        "holdout_velocity": metrics_hold_vel,
        "all_timesteps_vorticity": metrics_all_omega,
        "holdout_vorticity": metrics_hold_omega,
    }

    out_path = Path(args.output_dir) / "spectral_validation.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n  Report saved to {out_path}")


if __name__ == "__main__":
    main()
