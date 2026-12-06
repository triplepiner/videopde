#!/usr/bin/env python
"""PDE discovery from synthetic particle video (stand-in for Stages 0–1).

Instead of feeding SINDy the solver's velocity, we film the flow:

    1. seed passive tracer particles and advect them with the 2D NS
       Re=100 ground-truth velocity (periodic cubic interpolation, RK4),
    2. render each snapshot as an 8-bit grayscale camera frame
       (Gaussian particle images, random brightness, sensor noise),
    3. estimate velocity from the frames alone with dense optical flow
       (forward/backward flow averaged → 2nd-order accurate in time),
       band-limited resampling onto the 128² analysis grid,
    4. run the vorticity-form discovery (spectral derivatives, STLSQ).

The true velocity is used only to move the particles (the "experiment")
and to score the estimate; it never enters the estimation path.

Usage:
    python scripts/run_video_discovery.py               # full sweep
    python scripts/run_video_discovery.py --quick       # one config
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.signal import savgol_filter

from videopde.discovery import (
    CandidateLibrary,
    SINDyDiscoverer,
    get_vorticity_ns_ground_truth,
    subsample_data,
)
from videopde.utils.spectral_derivatives import SpectralDerivatives
from videopde.utils.synthetic_renderer import load_ground_truth

CACHE = Path("outputs/video")


# ----------------------------------------------------------------------
# 1. Particle advection (the "physical experiment")
# ----------------------------------------------------------------------


def _interp(field_t0, field_t1, w, xy, h):
    """Periodic bicubic interpolation in space, linear in time."""
    idx = (xy / h).T  # (2, Np) continuous grid indices
    a = map_coordinates(field_t0, idx, order=3, mode="grid-wrap")
    b = map_coordinates(field_t1, idx, order=3, mode="grid-wrap")
    return (1 - w) * a + w * b


def advect_particles(u, v, t, L, n_particles, seed=0, substeps=4):
    """Positions (T, Np, 2) of passive particles seeded uniformly at t=0."""
    rng = np.random.default_rng(seed)
    N = u.shape[0]
    h = L / N
    xy = rng.uniform(0, L, size=(n_particles, 2))
    out = np.empty((len(t), n_particles, 2))
    out[0] = xy
    for k in range(len(t) - 1):
        dt = (t[k + 1] - t[k]) / substeps
        u0, u1, v0, v1 = u[..., k], u[..., k + 1], v[..., k], v[..., k + 1]

        def vel(p, w):
            return np.stack([_interp(u0, u1, w, p, h), _interp(v0, v1, w, p, h)], -1)

        for s in range(substeps):
            w0 = s / substeps
            dw = 1.0 / substeps
            k1 = vel(xy, w0)
            k2 = vel(xy + 0.5 * dt * k1, w0 + 0.5 * dw)
            k3 = vel(xy + 0.5 * dt * k2, w0 + 0.5 * dw)
            k4 = vel(xy + dt * k3, w0 + dw)
            xy = np.mod(xy + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), L)
        out[k + 1] = xy
    return out


# ----------------------------------------------------------------------
# 2. Camera rendering
# ----------------------------------------------------------------------


def render_frames(pos, L, res=512, sigma_px=1.0, noise=0.02, seed=0):
    """Render particle positions to uint8 frames (T, res, res), img[ix, iy].

    Pixel k is centred at x = k·L/res.  Particles are bilinearly splatted
    and blurred with a Gaussian PSF; brightness is random per particle.
    ``noise`` is the sensor-noise std as a fraction of full scale.
    """
    rng = np.random.default_rng(seed + 1)
    T, Np, _ = pos.shape
    bright = rng.uniform(0.5, 1.0, Np)
    h = L / res
    frames = np.empty((T, res, res), dtype=np.uint8)
    peak = None
    for k in range(T):
        g = pos[k] / h
        i0 = np.floor(g).astype(int)
        f = g - i0
        img = np.zeros((res, res))
        for dx, wx in ((0, 1 - f[:, 0]), (1, f[:, 0])):
            for dy, wy in ((0, 1 - f[:, 1]), (1, f[:, 1])):
                np.add.at(img, ((i0[:, 0] + dx) % res, (i0[:, 1] + dy) % res), bright * wx * wy)
        img = gaussian_filter(img, sigma_px, mode="wrap")
        if peak is None:
            peak = np.percentile(img[img > 0], 99.5)
        img = 0.85 * img / peak + noise * rng.standard_normal(img.shape)
        frames[k] = np.clip(np.round(255 * img), 0, 255).astype(np.uint8)
    return frames


# ----------------------------------------------------------------------
# 3. Velocity estimation from frames only
# ----------------------------------------------------------------------


def _flow(a, b, method, pad=32):
    """Dense flow a→b on a periodic image; returns (res, res, 2) as (d_ix, d_iy)."""
    A = np.pad(a, pad, mode="wrap")
    B = np.pad(b, pad, mode="wrap")
    if method == "dis":
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        dis.setFinestScale(0)
        dis.setPatchSize(8)
        dis.setPatchStride(2)
        dis.setVariationalRefinementIterations(10)
        fl = dis.calc(A, B, None)
    elif method == "farneback":
        fl = cv2.calcOpticalFlowFarneback(A, B, None, 0.5, 4, 21, 5, 7, 1.5, 0)
    else:
        raise ValueError(method)
    fl = fl[pad:-pad, pad:-pad]
    # cv2: channel 0 = along columns (iy), channel 1 = along rows (ix)
    return np.stack([fl[..., 1], fl[..., 0]], -1).astype(np.float64)


def _resample(f, n_out):
    """Band-limited (Fourier-truncation) resampling of a periodic field."""
    n_in = f.shape[0]
    F = np.fft.fft2(f)
    half = n_out // 2
    idx = np.r_[0:half, n_in - half:n_in]
    G = F[np.ix_(idx, idx)]
    G[half, :] = 0  # drop the ambiguous Nyquist row/col
    G[:, half] = 0
    return np.fft.ifft2(G).real * (n_out / n_in) ** 2


def lowpass(f, kc):
    """Sharp isotropic spectral cutoff |k| ≤ kc on the leading two axes."""
    n = f.shape[0]
    k = np.fft.fftfreq(n, d=1.0 / n)
    mask = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2) <= kc
    F = np.fft.fft2(f, axes=(0, 1))
    F[~mask] = 0
    return np.fft.ifft2(F, axes=(0, 1)).real


def knee_cutoff(vel, L):
    """Data-driven low-pass cutoff from the *estimated* field only.

    The time-averaged radial spectrum of the estimated vorticity falls
    with k until the (blue) flow-estimation noise floor takes over and it
    rises again; the minimum of the lightly smoothed spectrum marks
    where noise starts to dominate.
    """
    n = vel.shape[0]
    om = SpectralDerivatives(L / n, L / n).curl(vel[..., 0], vel[..., 1])
    k = np.fft.fftfreq(n, d=1.0 / n)
    K = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2).round().astype(int)
    P = (np.abs(np.fft.fft2(om, axes=(0, 1))) ** 2).mean(-1)
    spec = np.bincount(K.ravel(), P.ravel())
    sm = np.convolve(spec, np.ones(3) / 3, "same")
    return int(2 + np.argmin(sm[2 : n // 2])), spec[: n // 2]


def denoise(vel, L, mode):
    """'none' | 'knee' (spatial cutoff at the spectral knee) | 'knee+sg'
    (plus a 9-frame cubic Savitzky–Golay filter in time)."""
    if mode == "none":
        return vel, None
    kc, _ = knee_cutoff(vel, L)
    out = lowpass(vel, kc)
    if mode == "knee+sg":
        out = savgol_filter(out, 9, 3, axis=2, mode="interp")
    return out, kc


def estimate_velocity(frames, dt, L, n_grid=128, method="dis"):
    """Velocity on the n_grid² grid at frames 1..T-2, shape (n, n, T-2, 2).

    u(t) ≈ [d(t→t+1) − d(t→t−1)] / (2 dt): averaging forward and backward
    displacements cancels the O(dt) material-acceleration bias.
    """
    T, res, _ = frames.shape
    h = L / res
    out = np.empty((n_grid, n_grid, T - 2, 2))
    for k in range(1, T - 1):
        fwd = _flow(frames[k], frames[k + 1], method)
        bwd = _flow(frames[k], frames[k - 1], method)
        disp = 0.5 * (fwd - bwd) * h / dt
        for c in range(2):
            out[:, :, k - 1, c] = _resample(disp[..., c], n_grid)
    return out


# ----------------------------------------------------------------------
# 4. Discovery
# ----------------------------------------------------------------------


def discover(vel, dt, L, Re, threshold, n_sub=100_000, seed=42):
    N = vel.shape[0]
    dx = L / N
    ops = SpectralDerivatives(dx, dx)
    lib = CandidateLibrary(poly_degree=2, deriv_order=2, include_advection=True, spatial_dim=2)
    theta, target, feat = lib.build_vorticity({"velocity": vel, "dt": dt}, (dx, dx), ops)
    theta, target = subsample_data(theta, target, n_sub, seed=seed)
    gt, _ = get_vorticity_ns_ground_truth(2, Re, feat)
    gt = gt["domega/dt"]
    disc = SINDyDiscoverer(threshold=threshold, max_iter=50, alpha=1e-6, normalize=False)
    eq = disc.discover_stlsq(theta, target.ravel(), feat, "omega")
    m = eq.compare_to_ground_truth(gt)
    coeffs = {feat[i]: float(eq.coefficients[i]) for i in eq.active_terms}
    errs = m["per_term_error"]
    return {
        "f1": m["f1"], "precision": m["precision"], "recall": m["recall"],
        "n_spurious": len(m["false_positives"]), "missed": sorted(m["false_negatives"]),
        "max_coeff_error": float(max(errs.values())) if errs else float("nan"),
        "mean_coeff_error": float(np.mean(list(errs.values()))) if errs else float("nan"),
        "r_squared": float(eq.r_squared),
        "equation": eq.to_symbolic(), "coefficients": coeffs,
    }


def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------


def get_frames(data, n_particles, noise, n_frames, res, seed=0):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"frames_np{n_particles}_noise{noise}_T{n_frames}_res{res}_s{seed}.npz"
    if f.exists():
        return np.load(f)["frames"]
    u, v, t, L = data["u"], data["v"], data["t"], data["L"]
    t0 = time.time()
    pos = advect_particles(u[..., :n_frames], v[..., :n_frames], t[:n_frames], L, n_particles, seed)
    frames = render_frames(pos, L, res=res, noise=noise, seed=seed)
    np.savez_compressed(f, frames=frames)
    print(f"    rendered {n_frames} frames, {n_particles} particles ({time.time() - t0:.0f}s)")
    return frames


def make_figures(results_path, frame_idx=75):
    """video_frames.* (qualitative) and video_sweep.* (robustness)."""
    import sys

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sys.path.insert(0, str(Path(__file__).parent))
    from make_paper_figures import GOLD, GRAY, NAVY, ORANGE, TEAL, save, setup_style

    setup_style()
    res = json.loads(Path(results_path).read_text())
    T = res["n_frames"]
    gt = load_ground_truth(Path("data/synthetic/re100/ground_truth.npz"))
    L = float(gt["domain_size"])
    u, v = gt["velocity_components"]
    ops = SpectralDerivatives(L / 128, L / 128)
    k = frame_idx  # index into the estimate arrays (= frame k+1)
    w_true = ops.curl(u[..., k + 1], v[..., k + 1])
    frames = np.load(CACHE / f"frames_np16000_noise0.02_T{T}_res{res['image_res']}_s0.npz")["frames"]
    vel = np.load(CACHE / f"vel_np16000_noise0.02_dis_T{T}.npy")
    w_raw = ops.curl(vel[..., k, 0], vel[..., k, 1])
    vel_d, kc = denoise(vel, L, "knee+sg")
    w_den = ops.curl(vel_d[..., k, 0], vel_d[..., k, 1])
    _, spec_est = knee_cutoff(vel, L)
    om_t_all = ops.curl(u[..., 1:T - 1], v[..., 1:T - 1])
    n = 128
    kk = np.fft.fftfreq(n, d=1.0 / n)
    K = np.sqrt(kk[:, None] ** 2 + kk[None, :] ** 2).round().astype(int)
    spec_true = np.bincount(K.ravel(), ((np.abs(np.fft.fft2(om_t_all, axes=(0, 1))) ** 2).mean(-1)).ravel())[: n // 2]

    fig, ax = plt.subplots(1, 5, figsize=(14, 2.9), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.25]})
    crop = frames[k + 1][:192, :192]
    ax[0].imshow(crop.T, origin="lower", cmap="gray", vmin=0, vmax=255,
                 extent=[0, 192 * L / res["image_res"]] * 2)
    ax[0].set_title("(a) camera frame (crop)")
    lim = np.abs(w_true).max()
    for a, w, title in [(ax[1], w_true, "(b) true $\\omega$"),
                        (ax[2], w_raw, "(c) $\\omega$ from optical flow"),
                        (ax[3], w_den, f"(d) + spectral cutoff ($k_c$={kc}) + SG")]:
        a.imshow(w.T, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim, extent=[0, L, 0, L])
        a.set_title(title)
    for a in ax[:4]:
        a.grid(False)
        a.set_xticks([])
        a.set_yticks([])
    ks = np.arange(1, n // 2)
    ax[4].semilogy(ks, spec_true[1:], color=NAVY, lw=1.6, label="true $\\omega$")
    ax[4].semilogy(ks, spec_est[1:], color=ORANGE, lw=1.6, label="estimated $\\omega$")
    ax[4].axvline(kc, color=GRAY, ls="--", lw=1)
    ax[4].text(kc + 1, spec_est[1:].max() * 1e-2, f"knee $k^*$={kc}", fontsize=8, color="#555")
    ax[4].set_ylim(spec_est[1:].min() * 0.1, spec_true[1:].max() * 5)
    ax[4].set_xlabel("wavenumber $|k|$")
    ax[4].set_title("(e) vorticity spectrum")
    ax[4].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    save(fig, "video_frames")

    # ---- sweep ----
    runs = res["runs"]
    sty = {"none": ("no denoising", GRAY, "o"), "knee": ("spectral cutoff", GOLD, "s"),
           "knee+sg": ("cutoff + temporal SG", TEAL, "D")}
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8), sharey=True)
    panels = [
        (ax[0], lambda r: r["image_noise"] == 0.02 and r["flow"] == "dis", "n_particles",
         lambda x: x / res["image_res"] ** 2, "particles per pixel", "(a) seeding density (2% noise)"),
        (ax[1], lambda r: r["n_particles"] == 16000 and r["flow"] == "dis", "image_noise",
         lambda x: 100 * x, "sensor noise (% full scale)", "(b) camera noise (16k particles)"),
    ]
    for a, sel, key, tx, xl, title in panels:
        for mode, (lab, c, m) in sty.items():
            rr = sorted([r for r in runs if sel(r) and r["denoise"] == mode], key=lambda r: r[key])
            if not rr:
                continue
            x = [tx(r[key]) for r in rr]
            y = [100 * (r["max_coeff_error"] if r["recall"] == 1 else np.nan) for r in rr]
            a.plot(x, y, color=c, lw=1.6, label=lab)
            for xi, r in zip(x, rr):
                yi = 100 * r["max_coeff_error"]
                a.scatter([xi], [yi], marker=m, s=36, zorder=3,
                          facecolor=c if r["f1"] == 1 else "white", edgecolor=c, lw=1.4)
        a.set_xlabel(xl)
        a.set_yscale("log")
        a.set_title(title)
    ax[0].set_xscale("log")
    ax[0].set_ylabel("max coeff. error (%)")
    ax[0].legend(fontsize=7.5, loc="lower left")
    ax[1].text(0.98, 0.03, "filled = exact structure (F1 = 1)", transform=ax[1].transAxes, fontsize=7.5,
               color="#555", ha="right")
    fig.tight_layout()
    save(fig, "video_sweep")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--figures-only", action="store_true")
    p.add_argument("--n-frames", type=int, default=150)
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--output", default="results/video_discovery.json")
    args = p.parse_args()
    if args.figures_only:
        make_figures(args.output)
        return

    gt = load_ground_truth(Path("data/synthetic/re100/ground_truth.npz"))
    u_true, v_true = gt["velocity_components"]
    data = {"u": u_true, "v": v_true, "t": np.asarray(gt["time"]), "L": float(gt["domain_size"])}
    Re = float(gt["Re"])
    nu = 1.0 / Re
    T = args.n_frames
    dt = float(data["t"][1] - data["t"][0])
    L = data["L"]
    vel_true = np.stack([u_true, v_true], -1)[:, :, 1:T - 1, :]  # matches estimate frames

    results = {"Re": Re, "dt": dt, "n_frames": T, "image_res": args.res, "grid": 128,
               "threshold": nu / 2, "runs": []}
    ref = discover(vel_true, dt, L, Re, nu / 2)
    results["oracle_same_frames"] = ref
    print(f"oracle (same frames): F1={ref['f1']:.2f} max err={ref['max_coeff_error']:.3%}")

    if args.quick:
        configs = [(16000, 0.02, "dis")]
    else:
        configs = [(n, 0.02, "dis") for n in (4000, 16000, 64000)] + \
                  [(16000, nz, "dis") for nz in (0.0, 0.05, 0.10)] + \
                  [(16000, 0.02, "farneback")]

    filters = ["none", "knee", "knee+sg"]
    for n_p, noise, method in configs:
        print(f"\n== particles={n_p} noise={noise} flow={method}")
        frames = get_frames(data, n_p, noise, T, args.res)
        t0 = time.time()
        cache = CACHE / f"vel_np{n_p}_noise{noise}_{method}_T{T}.npy"
        if cache.exists():
            vel = np.load(cache)
        else:
            vel = estimate_velocity(frames, dt, L, method=method)
            np.save(cache, vel)
        t_flow = time.time() - t0
        for mode in filters:
            v_use, kc = denoise(vel, L, mode)
            err_v = rel_l2(v_use, vel_true)
            om_e = SpectralDerivatives(L / 128, L / 128).curl(v_use[..., 0], v_use[..., 1])
            om_t = SpectralDerivatives(L / 128, L / 128).curl(vel_true[..., 0], vel_true[..., 1])
            err_w = rel_l2(om_e, om_t)
            r = discover(v_use, dt, L, Re, nu / 2)
            r.update(n_particles=n_p, image_noise=noise, flow=method, denoise=mode, lowpass_kc=kc,
                     vel_rel_l2=err_v, vort_rel_l2=err_w, flow_seconds=t_flow,
                     particles_per_pixel=n_p / args.res**2)
            results["runs"].append(r)
            print(f"   {mode:8s} kc={str(kc):>4}: |u| err={err_v:.3%} |ω| err={err_w:.3%} "
                  f"F1={r['f1']:.2f} spurious={r['n_spurious']} max err={r['max_coeff_error']:.3%}")
            print(f"            {r['equation']}")
            Path(args.output).write_text(json.dumps(results, indent=2))
    print(f"→ wrote {args.output}")
    make_figures(args.output)


if __name__ == "__main__":
    main()
