#!/usr/bin/env python
"""Forward validation of the discovered 3D vorticity equation.

1. Discover ∂ω_i/∂t on the first ``n_train`` snapshots (spectral
   derivatives, resolved-band projection, STLSQ with λ = ν/2).
2. Integrate the *discovered* right-hand side — every active library term
   with its discovered coefficient — from snapshot n_train-1 with a
   pseudospectral vorticity solver (Biot-Savart velocity recovery, 2/3
   dealiasing, RK4).
3. Compare against the stored data on all later snapshots, alongside two
   references: the true equation integrated by the same solver (solver
   floor) and persistence (ω frozen at the initial snapshot).

Usage:
    python scripts/run_3d_forward.py --re 100 500
"""

from __future__ import annotations

import argparse
import json
import re as regex
import time
from pathlib import Path

import numpy as np
import scipy.fft as sfft

from videopde.discovery import CandidateLibrary, SINDyDiscoverer
from videopde.utils.spectral_derivatives import SpectralDerivatives
from videopde.utils.synthetic_renderer import load_ground_truth

AX = {"x": 0, "y": 1, "z": 2}
VEL = {"u": 0, "v": 1, "w": 2}
COMP = ["omega_x", "omega_y", "omega_z"]


class VorticitySolver:
    """Pseudospectral integrator for ∂ω/∂t = Σ_j ξ_j θ_j(ω, u) on [0, 2π)³."""

    def __init__(self, N: int, coeffs: list[dict[str, float]], workers: int = 2):
        self.N = N
        self.coeffs = coeffs
        self.workers = workers
        k = np.fft.fftfreq(N, 1.0 / N)
        self.K = np.stack(np.meshgrid(k, k, k, indexing="ij"))
        self.k2 = (self.K ** 2).sum(0)
        self.k2[0, 0, 0] = 1.0
        m = np.abs(k) <= N // 3
        self.dealias = m[:, None, None] & m[None, :, None] & m[None, None, :]

    def fft(self, f):
        return sfft.fftn(f, workers=self.workers)

    def ifft(self, F):
        return sfft.ifftn(F, workers=self.workers).real

    def velocity_hat(self, w_hat):
        # u = ∇ × ψ with -∇²ψ = ω  →  û = i k × ω̂ / |k|²
        K = self.K
        u_hat = 1j * np.stack([
            K[1] * w_hat[2] - K[2] * w_hat[1],
            K[2] * w_hat[0] - K[0] * w_hat[2],
            K[0] * w_hat[1] - K[1] * w_hat[0],
        ]) / self.k2
        u_hat[:, 0, 0, 0] = 0.0
        return u_hat

    def rhs_hat(self, w_hat):
        wd = w_hat * self.dealias
        ud = self.velocity_hat(wd)
        cache: dict[str, np.ndarray] = {}

        def field(name):
            if name in cache:
                return cache[name]
            if name == "1":
                out = np.ones((self.N,) * 3)
            elif m := regex.fullmatch(r"omega_([xyz])\^2", name):
                out = field(f"omega_{m[1]}") ** 2
            elif m := regex.fullmatch(r"omega_([xyz])", name):
                out = self.ifft(wd[AX[m[1]]])
            elif name in VEL:
                out = self.ifft(ud[VEL[name]])
            elif m := regex.fullmatch(r"d(omega_[xyz]|u|v|w)/d([xyz])", name):
                src = wd[AX[m[1][-1]]] if m[1].startswith("omega") else ud[VEL[m[1]]]
                out = self.ifft(1j * self.K[AX[m[2]]] * src)
            elif m := regex.fullmatch(r"d2(omega_[xyz])/d([xyz])2", name):
                out = self.ifft(-(self.K[AX[m[2]]] ** 2) * wd[AX[m[1][-1]]])
            elif m := regex.fullmatch(r"d2(omega_[xyz])/d([xyz])d([xyz])", name):
                out = self.ifft(-self.K[AX[m[2]]] * self.K[AX[m[3]]] * wd[AX[m[1][-1]]])
            else:
                raise KeyError(name)
            cache[name] = out
            return out

        out = np.empty_like(w_hat)
        for i, cmap in enumerate(self.coeffs):
            acc = np.zeros((self.N,) * 3)
            for term, c in cmap.items():
                val = np.ones((self.N,) * 3)
                for factor in term.split("*"):
                    val = val * field(factor)
                acc += c * val
            out[i] = self.fft(acc) * self.dealias
        return out

    def run(self, w0, times, dt_max=1 / 60):
        w_hat = np.stack([self.fft(w0[..., i]) for i in range(3)])
        outs = [w0]
        for t0, t1 in zip(times[:-1], times[1:]):
            n = int(np.ceil((t1 - t0) / dt_max - 1e-9))
            h = (t1 - t0) / n
            for _ in range(n):
                k1 = self.rhs_hat(w_hat)
                k2 = self.rhs_hat(w_hat + 0.5 * h * k1)
                k3 = self.rhs_hat(w_hat + 0.5 * h * k2)
                k4 = self.rhs_hat(w_hat + h * k3)
                w_hat = w_hat + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            outs.append(np.stack([self.ifft(w_hat[i]) for i in range(3)], -1))
        return outs


def true_coeffs(nu):
    out = []
    for c, vc in zip("xyz", "uvw"):
        m = {f"d2omega_{c}/d{a}2": nu for a in "xyz"}
        m.update({f"{v}*domega_{c}/d{a}": -1.0 for v, a in zip("uvw", "xyz")})
        m.update({f"omega_{a}*d{vc}/d{a}": 1.0 for a in "xyz"})
        out.append(m)
    return out


def band(f, N):
    k = np.fft.fftfreq(N, 1.0 / N)
    m = np.abs(k) <= N // 3
    mask = m[:, None, None] & m[None, :, None] & m[None, None, :]
    F = sfft.fftn(f, axes=(0, 1, 2), workers=2)
    F *= mask.reshape(mask.shape + (1,) * (f.ndim - 3))
    return sfft.ifftn(F, axes=(0, 1, 2), workers=2).real


def discover(vel, dx, dt, nu, n_sub=100_000, chunk=8):
    """Band-projected spectral discovery, built in overlapping time chunks.

    Each chunk of ``chunk`` snapshots yields ``chunk - 2`` interior times;
    consecutive chunks overlap by 2 so every interior time is used once.
    Peak memory is one chunk's library (~0.7 GB at 64³ × 6 × 55).
    """
    N, T = vel.shape[0], vel.shape[3]
    ops = SpectralDerivatives(dx, dx, dx)
    lib = CandidateLibrary(poly_degree=2, deriv_order=2, include_advection=True, spatial_dim=3)
    starts = list(range(0, T - 2, chunk - 2))
    per_chunk = n_sub // len(starts) + 1
    rng = np.random.default_rng(42)
    thetas, targets = [], []
    for s0 in starts:
        v = vel[..., s0: min(s0 + chunk, T), :]
        if v.shape[3] < 3:
            continue
        v = np.stack([band(v[..., c], N) for c in range(3)], -1)
        theta, target, feat = lib.build_vorticity({"velocity": v, "dt": dt}, (dx,) * 3, ops)
        T_in = v.shape[3] - 2
        theta = theta.reshape(N, N, N, T_in, -1)
        for j in range(theta.shape[-1]):
            theta[..., j] = band(theta[..., j], N)
        target = band(target.reshape(N, N, N, T_in, 3), N).reshape(-1, 3)
        theta = theta.reshape(-1, theta.shape[-1])
        idx = rng.choice(theta.shape[0], size=min(per_chunk, theta.shape[0]), replace=False)
        thetas.append(theta[idx].copy())
        targets.append(target[idx].copy())
        del theta, target
    theta = np.concatenate(thetas)
    target = np.concatenate(targets)
    disc = SINDyDiscoverer(threshold=nu / 2, max_iter=50, alpha=1e-6, normalize=False)
    coeffs, eqs = [], []
    for i, c in enumerate(COMP):
        eq = disc.discover_stlsq(theta, target[:, i], feat, c)
        coeffs.append({feat[j]: float(eq.coefficients[j]) for j in eq.active_terms})
        eqs.append(eq.to_symbolic())
    return coeffs, eqs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--re", nargs="+", type=int, default=[100, 500])
    p.add_argument("--n-train", type=int, default=32)
    p.add_argument("--n-end", type=int, default=60)
    p.add_argument("--output", default="results/3d_forward.json")
    args = p.parse_args()

    results = []
    for Re in args.re:
        d = load_ground_truth(Path("data/synthetic") / f"3d_re{Re}" / "ground_truth.npz")
        vel = np.stack(d["velocity_components"], -1)
        N = vel.shape[0]
        dx = 2 * np.pi / N
        t = np.asarray(d["time"])
        dt = float(t[1] - t[0])
        nu = 1.0 / Re
        t0 = time.time()
        coeffs, eqs = discover(vel[..., : args.n_train, :], dx, dt, nu)
        n_terms = sum(len(c) for c in coeffs)
        print(f"Re={Re}: discovered {n_terms} terms on t ≤ {t[args.n_train - 1]:.2f} "
              f"({time.time() - t0:.0f}s)")

        ops = SpectralDerivatives(dx, dx, dx)
        idx = np.arange(args.n_train - 1, args.n_end)
        truth = [np.stack(ops.curl(*(vel[..., i, c] for c in range(3))), -1) for i in idx]
        times = t[idx]

        curves = {}
        for name, cf in [("discovered", coeffs), ("true_pde", true_coeffs(nu))]:
            t1 = time.time()
            pred = VorticitySolver(N, cf).run(truth[0], times)
            curves[name] = [float(np.linalg.norm(a - b) / np.linalg.norm(b)) for a, b in zip(pred, truth)]
            print(f"  {name:10s} rel L2 at end = {curves[name][-1]:.3e}  ({time.time() - t1:.0f}s)")
        curves["persistence"] = [float(np.linalg.norm(truth[0] - b) / np.linalg.norm(b)) for b in truth]
        print(f"  persistence rel L2 at end = {curves['persistence'][-1]:.3e}")
        results.append(dict(Re=Re, n_train=args.n_train, t_train_end=float(times[0]),
                            t_end=float(times[-1]), n_terms=n_terms, equations=eqs,
                            times=times.tolist(), curves=curves))
        Path(args.output).write_text(json.dumps(results, indent=2))
    print(f"→ wrote {args.output}")


if __name__ == "__main__":
    main()
