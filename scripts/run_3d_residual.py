#!/usr/bin/env python
"""Residual of the true 3D vorticity equation on the stored data, per snapshot.

Diagnoses where the data stops satisfying ∂ω/∂t = -(u·∇)ω + (ω·∇)u + ν∇²ω
as computed from the stored (full-spectrum) fields, and whether projecting
onto the resolved band |k_i| ≤ N/3 restores it.  Reports
||residual|| / ||ν∇²ω|| so the scale is the smallest physical term.

Usage:
    python scripts/run_3d_residual.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from videopde.utils.spectral_derivatives import SpectralDerivatives


def band(f):
    N = f.shape[0]
    k = np.fft.fftfreq(N, 1.0 / N)
    m = np.abs(k) <= N // 3
    return np.fft.ifftn(np.fft.fftn(f) * (m[:, None, None] & m[None, :, None] & m[None, None, :])).real


def main():
    out = {}
    for Re in [100, 500]:
        d = np.load(f"data/synthetic/3d_re{Re}/ground_truth.npz")
        t = d["time"]
        dt = float(t[1] - t[0])
        N = d["velocity_0"].shape[0]
        nu = float(d["nu"])
        ops = SpectralDerivatives(*(2 * np.pi / N,) * 3)
        vel = lambda i: [d[f"velocity_{c}"][..., i] for c in range(3)]
        curl = lambda u: list(ops.curl(*u))
        rows = []
        for i in range(1, 60, 2):
            rec = {"t": float(t[i])}
            for mode in ["raw", "band"]:
                P = band if mode == "band" else (lambda f: f)
                u = [P(c) for c in vel(i)]
                w = curl(u)
                wp = curl([P(c) for c in vel(i + 1)])
                wm = curl([P(c) for c in vel(i - 1)])
                res2 = dif2 = 0.0
                for k in range(3):
                    adv = -sum(u[j] * ops.partial(w[k], j, 1) for j in range(3))
                    st = sum(w[j] * ops.partial(u[k], j, 1) for j in range(3))
                    dif = nu * sum(ops.partial(w[k], j, 2) for j in range(3))
                    r = P((wp[k] - wm[k]) / (2 * dt) - adv - st - dif)
                    res2 += float((r ** 2).sum())
                    dif2 += float((dif ** 2).sum())
                rec[mode] = float(np.sqrt(res2 / dif2))
            rows.append(rec)
            print(f"Re={Re} t={rec['t']:.2f} raw={rec['raw']:.3f} band={rec['band']:.3f}", flush=True)
        out[str(Re)] = rows
    Path("results/3d_residual.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
