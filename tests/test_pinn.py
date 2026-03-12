"""Test PINN validation module on Mac CPU.

All tests use tiny architectures and few iterations — just enough
to verify correctness, not convergence.
"""

import json
import sys
import traceback

import numpy as np
import torch

# ======================================================================
# TEST 1: SIREN architecture and autograd
# ======================================================================


def test_siren_architecture():
    print("=" * 60)
    print("TEST 1: SIREN architecture + autograd derivatives")
    print("=" * 60)

    from videopde.validation.pinn import SirenNetwork

    net = SirenNetwork(d_in=3, d_out=3, hidden_dim=64, num_layers=3, omega_0=30.0)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"  Param count: {n_params:,}")

    # Forward pass
    x = torch.randn(100, 3)
    y = net(x)
    print(f"  Input shape:  {tuple(x.shape)}")
    print(f"  Output shape: {tuple(y.shape)}")
    assert y.shape == (100, 3), f"Expected (100, 3), got {y.shape}"

    # First derivatives of u-component (output[:, 0]) w.r.t. inputs
    x = torch.randn(100, 3, requires_grad=True)
    y = net(x)
    u = y[:, 0]  # u-component

    grad_u = torch.autograd.grad(
        u.sum(), x, create_graph=True, retain_graph=True
    )[0]
    print(f"  grad(u) shape: {tuple(grad_u.shape)}  (du/dx, du/dy, du/dt)")
    assert grad_u.shape == (100, 3)
    assert torch.isfinite(grad_u).all(), "First derivatives contain NaN/Inf!"

    # Second derivative: d²u/dx²
    du_dx = grad_u[:, 0]
    grad2_u = torch.autograd.grad(
        du_dx.sum(), x, create_graph=True, retain_graph=True
    )[0]
    d2u_dx2 = grad2_u[:, 0]
    print(f"  d²u/dx² shape: {tuple(d2u_dx2.shape)}")
    assert d2u_dx2.shape == (100,)
    assert torch.isfinite(d2u_dx2).all(), "Second derivatives contain NaN/Inf!"

    # Mixed derivative: d²u/dxdy
    d2u_dxdy = grad2_u[:, 1]
    assert torch.isfinite(d2u_dxdy).all(), "Mixed derivatives contain NaN/Inf!"

    # Verify backward works (loss is differentiable)
    loss = (d2u_dx2 ** 2).mean()
    loss.backward()
    assert x.grad is None or torch.isfinite(net.hidden[0].linear.weight.grad).all()
    print(f"  Backward through second derivatives: OK")

    # Check SIREN initialization distribution
    w0 = net.hidden[0].linear.weight.data
    w1 = net.hidden[1].linear.weight.data
    print(f"  First layer weight range: [{w0.min():.4f}, {w0.max():.4f}]"
          f"  (expected ~[-{1/3:.4f}, {1/3:.4f}])")
    import math
    expected_bound = math.sqrt(6.0 / 64) / 30.0
    print(f"  Hidden layer weight range: [{w1.min():.4f}, {w1.max():.4f}]"
          f"  (expected ~[-{expected_bound:.4f}, {expected_bound:.4f}])")

    print("  PASS\n")
    return True


# ======================================================================
# TEST 2: PDE residual computation
# ======================================================================


def test_pde_residual():
    print("=" * 60)
    print("TEST 2: PDE residual computation")
    print("=" * 60)

    from videopde.config import ValidationConfig
    from videopde.discovery.sindy import DiscoveredPDE
    from videopde.validation.pinn import ValidationPINN

    # Create mock discovered NS vorticity equation:
    #   domega/dt = -1.0 * u*domega/dx - 1.0 * v*domega/dy
    #              + 0.01 * d2omega/dx2 + 0.01 * d2omega/dy2
    feature_names = [
        "1", "omega", "omega^2",
        "domega/dx", "domega/dy",
        "d2omega/dx2", "d2omega/dy2", "d2omega/dxdy",
        "u*domega/dx", "v*domega/dy",
    ]
    coeffs = np.zeros(len(feature_names))
    coeffs[5] = 0.01   # d2omega/dx2 (Laplacian)
    coeffs[6] = 0.01   # d2omega/dy2 (Laplacian)
    coeffs[8] = -1.0   # u*domega/dx (advection)
    coeffs[9] = -1.0   # v*domega/dy (advection)

    eq = DiscoveredPDE(
        coefficients=coeffs,
        active_terms=[5, 6, 8, 9],
        feature_names=feature_names,
        component_name="omega",
        method="stlsq",
        r_squared=0.998,
    )
    print(f"  Mock equation: {eq.to_symbolic()}")

    # For a vorticity PINN we need omega as the single "velocity" component,
    # plus u and v are external fields. But to_pinn_residual expects
    # fields dict with u, v, omega and their derivatives.
    # The ValidationPINN computes u,v as outputs of the network — but for
    # vorticity form, we only have 1 "equation" with component_name="omega".
    # The network outputs (omega, p) with D=1.
    #
    # Problem: the residual function needs fields['u'] and fields['v'] for
    # advection terms, but the network only outputs omega.
    # For this test, let's use a simplified 2-component velocity form instead.

    # Use 2-component velocity form for testing (u, v)
    vel_features = [
        "1", "u", "v", "u^2", "u*v", "v^2",
        "du/dx", "du/dy", "dv/dx", "dv/dy",
        "d2u/dx2", "d2u/dy2", "d2v/dx2", "d2v/dy2",
        "d2u/dxdy", "d2v/dxdy",
        "(u.grad)u", "(u.grad)v",
    ]
    # Equation for du/dt: advection + diffusion
    coeffs_u = np.zeros(len(vel_features))
    coeffs_u[10] = 0.01  # d2u/dx2
    coeffs_u[11] = 0.01  # d2u/dy2
    coeffs_u[16] = -1.0  # (u.grad)u

    eq_u = DiscoveredPDE(
        coefficients=coeffs_u,
        active_terms=[10, 11, 16],
        feature_names=vel_features,
        component_name="u",
    )

    coeffs_v = np.zeros(len(vel_features))
    coeffs_v[12] = 0.01  # d2v/dx2
    coeffs_v[13] = 0.01  # d2v/dy2
    coeffs_v[17] = -1.0  # (u.grad)v

    eq_v = DiscoveredPDE(
        coefficients=coeffs_v,
        active_terms=[12, 13, 17],
        feature_names=vel_features,
        component_name="v",
    )

    config = ValidationConfig(
        hidden_dim=64, num_layers=3, omega_0=10.0,
        num_iterations=50, num_collocation=200,
    )

    domain_bounds = [(0.0, 1.0), (0.0, 1.0), (0.0, 0.2)]

    pinn = ValidationPINN(
        config=config,
        equations=[eq_u, eq_v],
        spatial_dim=2,
        domain_bounds=domain_bounds,
        device="cpu",
    )
    print(f"  Network outputs: {pinn.network.d_out} (u, v, p)")

    # Compute residual at random points
    coords = torch.rand(50, 3) * torch.tensor([1.0, 1.0, 0.2])
    coords.requires_grad_(True)
    residuals = pinn.compute_pde_residual(coords)

    print(f"  Number of residual components: {len(residuals)}")
    for i, r in enumerate(residuals):
        print(f"    residual[{i}] shape: {tuple(r.shape)}, "
              f"finite: {torch.isfinite(r).all()}, "
              f"mean |r|: {r.abs().mean().item():.6f}")
        assert r.shape == (50,), f"Expected (50,), got {r.shape}"
        assert torch.isfinite(r).all(), f"Residual {i} has NaN/Inf!"

    # Check that loss is differentiable
    loss = sum(r.pow(2).mean() for r in residuals)
    loss.backward()
    print(f"  Loss = {loss.item():.6f}")
    print(f"  Backward through PDE residual: OK")

    # Divergence
    coords2 = torch.rand(50, 3) * torch.tensor([1.0, 1.0, 0.2])
    div = pinn.compute_divergence(coords2)
    print(f"  Divergence shape: {tuple(div.shape)}, "
          f"mean |div|: {div.abs().mean().item():.6f}")

    print("  PASS\n")
    return True


# ======================================================================
# TEST 3: Mini PINN training (50 iterations)
# ======================================================================


def test_mini_training():
    print("=" * 60)
    print("TEST 3: Mini PINN training (50 iterations)")
    print("=" * 60)

    from videopde.config import ValidationConfig
    from videopde.discovery.sindy import DiscoveredPDE
    from videopde.validation.pinn import ValidationPINN

    # Load synthetic data
    data = np.load("data/synthetic/re100/ground_truth.npz")
    u = data["u"]  # (64, 64, 20)
    v = data["v"]
    x = data["x"]  # (64,)
    y = data["y"]
    t = data["t"]  # (20,)
    nu = float(data["nu"])
    domain_size = float(data["domain_size"])
    print(f"  Data loaded: u={u.shape}, Re={1/nu:.0f}, "
          f"domain={domain_size}, T={len(t)}")

    dt = float(t[1] - t[0])
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])

    # Create mock discovered velocity-form equations
    vel_features = [
        "1", "u", "v", "u^2", "u*v", "v^2",
        "du/dx", "du/dy", "dv/dx", "dv/dy",
        "d2u/dx2", "d2u/dy2", "d2v/dx2", "d2v/dy2",
        "d2u/dxdy", "d2v/dxdy",
        "(u.grad)u", "(u.grad)v",
    ]

    coeffs_u = np.zeros(len(vel_features))
    coeffs_u[10] = nu    # d2u/dx2
    coeffs_u[11] = nu    # d2u/dy2
    coeffs_u[16] = -1.0  # (u.grad)u

    eq_u = DiscoveredPDE(
        coefficients=coeffs_u,
        active_terms=[10, 11, 16],
        feature_names=vel_features,
        component_name="u",
    )

    coeffs_v = np.zeros(len(vel_features))
    coeffs_v[12] = nu    # d2v/dx2
    coeffs_v[13] = nu    # d2v/dy2
    coeffs_v[17] = -1.0  # (u.grad)v

    eq_v = DiscoveredPDE(
        coefficients=coeffs_v,
        active_terms=[12, 13, 17],
        feature_names=vel_features,
        component_name="v",
    )

    # Small config for CPU testing
    config = ValidationConfig(
        hidden_dim=64, num_layers=3, omega_0=10.0,
        learning_rate=1e-3,
        num_iterations=50, num_collocation=200,
        lambda_data=10.0,  # strong IC fit
        lambda_pde=1.0,
        lambda_bc=0.1,
    )

    domain_bounds = [
        (0.0, domain_size),
        (0.0, domain_size),
        (float(t[0]), float(t[-1])),
    ]

    pinn = ValidationPINN(
        config=config,
        equations=[eq_u, eq_v],
        spatial_dim=2,
        domain_bounds=domain_bounds,
        device="cpu",
    )

    # Initial condition: velocity at t=0
    ic_field = np.stack([u[:, :, 0], v[:, :, 0]], axis=-1)  # (64, 64, 2)
    grid_coords = [x, y]

    print("  Training for 50 iterations...")
    history = pinn.train(
        initial_field=ic_field,
        grid_coords=grid_coords,
        n_iterations=50,
        n_collocation=200,
        n_ic=100,
    )

    # Check loss history
    total_loss = history["total"]
    print(f"  Loss at iter 0:  {total_loss[0]:.6f}")
    print(f"  Loss at iter 49: {total_loss[-1]:.6f}")
    print(f"  IC loss:  {history['ic'][0]:.6f} → {history['ic'][-1]:.6f}")
    print(f"  PDE loss: {history['pde'][0]:.6f} → {history['pde'][-1]:.6f}")

    any_nan = any(np.isnan(v) for v in total_loss)
    assert not any_nan, "Training produced NaN loss!"
    print(f"  No NaN in loss: OK")

    # Check loss decreased (at least a little)
    # Use a window average to be robust to noise
    early_avg = np.mean(total_loss[:5])
    late_avg = np.mean(total_loss[-5:])
    print(f"  Early avg loss: {early_avg:.6f}")
    print(f"  Late avg loss:  {late_avg:.6f}")
    decreased = late_avg < early_avg
    print(f"  Loss decreased: {decreased}")
    if not decreased:
        print("  WARNING: Loss didn't decrease — may need more iterations "
              "or tuning, but gradient flow is OK if no NaN")

    # predict_on_grid
    small_x = np.linspace(0, domain_size, 16)
    small_y = np.linspace(0, domain_size, 16)
    test_times = np.array([0.0, 0.05, 0.1])

    pred = pinn.predict_on_grid([small_x, small_y], test_times)
    print(f"  predict_on_grid shape: {pred.shape}  (expected (16, 16, 3, 2))")
    assert pred.shape == (16, 16, 3, 2), f"Expected (16, 16, 3, 2), got {pred.shape}"
    assert np.isfinite(pred).all(), "Predictions contain NaN/Inf!"

    print("  PASS\n")
    return True


# ======================================================================
# TEST 4: Validation metrics
# ======================================================================


def test_validation_metrics():
    print("=" * 60)
    print("TEST 4: Validation metrics")
    print("=" * 60)

    from videopde.validation.compare import (
        ValidationMetrics,
        relative_l2_error,
        pointwise_error,
        correlation_coefficient,
    )
    from videopde.discovery.sindy import DiscoveredPDE

    m = ValidationMetrics()

    # MSE of identical arrays
    a = np.random.randn(10, 10, 2)
    mse_val = m.mse(a, a)
    print(f"  MSE(identical): {mse_val}")
    assert mse_val == 0.0, f"MSE of identical arrays should be 0, got {mse_val}"

    # PSNR of identical arrays
    psnr_val = m.psnr(a, a)
    print(f"  PSNR(identical): {psnr_val}")
    assert psnr_val == float("inf"), f"PSNR of identical should be inf, got {psnr_val}"

    # Relative L2 of identical
    rl2 = m.relative_l2_error(a, a)
    print(f"  RelL2(identical): {rl2}")
    assert rl2 < 1e-10

    # Correlation of identical
    corr = m.correlation(a, a)
    print(f"  Correlation(identical): {corr:.6f}")
    assert abs(corr - 1.0) < 1e-6

    # Known error case
    b = a + 0.1 * np.random.randn(*a.shape)
    mse_known = m.mse(a, b)
    print(f"  MSE(noisy): {mse_known:.6f}")
    assert mse_known > 0

    # Torch-compatible functions
    at = torch.tensor(a, dtype=torch.float32)
    bt = torch.tensor(b, dtype=torch.float32)
    rl2_torch = relative_l2_error(at, at)
    print(f"  Torch RelL2(identical): {rl2_torch}")
    assert rl2_torch < 1e-6

    pe = pointwise_error(at, bt)
    print(f"  Pointwise error shape: {tuple(pe.shape)}")
    assert pe.shape == (10, 10)

    cc = correlation_coefficient(at, at)
    print(f"  Torch correlation(identical): {cc:.6f}")
    assert abs(cc - 1.0) < 1e-4

    # Structure accuracy test
    # Discovered: {advection_u, d2u_dx2, d2u_dy2, u} — 4 terms
    # GT: {advection_u, d2u_dx2, d2u_dy2} — 3 terms
    # TP=3, FP=1 (u), FN=0
    # Precision = 3/4 = 0.75, Recall = 3/3 = 1.0
    feature_names = [
        "1", "u", "v", "d2u/dx2", "d2u/dy2", "(u.grad)u",
    ]
    disc_coeffs = np.zeros(6)
    disc_coeffs[1] = 0.05   # u (false positive)
    disc_coeffs[3] = 0.01   # d2u/dx2
    disc_coeffs[4] = 0.01   # d2u/dy2
    disc_coeffs[5] = -1.0   # (u.grad)u

    eq_test = DiscoveredPDE(
        coefficients=disc_coeffs,
        active_terms=[1, 3, 4, 5],
        feature_names=feature_names,
        component_name="u",
    )

    gt_terms = {
        "du/dt": {
            "d2u/dx2": 0.01,
            "d2u/dy2": 0.01,
            "(u.grad)u": -1.0,
        }
    }

    sa = m.structure_accuracy([eq_test], gt_terms)
    print(f"  Structure accuracy: precision={sa['precision']:.4f}, "
          f"recall={sa['recall']:.4f}, F1={sa['f1']:.4f}")
    assert abs(sa["precision"] - 0.75) < 1e-6, \
        f"Expected precision=0.75, got {sa['precision']}"
    assert abs(sa["recall"] - 1.0) < 1e-6, \
        f"Expected recall=1.0, got {sa['recall']}"

    # Coefficient error test: discovered nu=0.0098 vs true nu=0.01
    feature_names2 = ["d2u/dx2"]
    coeffs2 = np.array([0.0098])
    eq_coeff = DiscoveredPDE(
        coefficients=coeffs2,
        active_terms=[0],
        feature_names=feature_names2,
        component_name="u",
    )
    gt_coeff = {"du/dt": {"d2u/dx2": 0.01}}
    ce = m.coefficient_error([eq_coeff], gt_coeff)
    err = ce["du/dt"]["d2u/dx2"]
    print(f"  Coefficient error (0.0098 vs 0.01): {err:.4f} (expected 0.02)")
    assert abs(err - 0.02) < 1e-6, f"Expected 0.02, got {err}"

    # Energy spectrum (smoke test)
    field = np.random.randn(32, 32, 2)
    k, E = m.energy_spectrum(field, dx=(0.1, 0.1))
    print(f"  Energy spectrum: {len(k)} bins, total E={E.sum():.2f}")
    assert len(k) == len(E)
    assert (E >= 0).all()

    print("  PASS\n")
    return True


# ======================================================================
# TEST 5: PipelineValidator end-to-end
# ======================================================================


def test_pipeline_validator():
    print("=" * 60)
    print("TEST 5: PipelineValidator end-to-end")
    print("=" * 60)

    from videopde.config import ValidationConfig
    from videopde.discovery.sindy import DiscoveredPDE
    from videopde.validation.compare import PipelineValidator

    # Load data
    data = np.load("data/synthetic/re100/ground_truth.npz")
    u = data["u"]  # (64, 64, 20)
    v = data["v"]
    nu = float(data["nu"])
    domain_size = float(data["domain_size"])
    t = data["t"]
    dt = float(t[1] - t[0])
    dx = domain_size / 64

    # Stack into (*spatial, T, D) format
    velocity = np.stack([u, v], axis=-1)  # (64, 64, 20, 2)
    print(f"  Velocity field: {velocity.shape}")

    # Create mock discovered equations (correct NS)
    vel_features = [
        "1", "u", "v", "u^2", "u*v", "v^2",
        "du/dx", "du/dy", "dv/dx", "dv/dy",
        "d2u/dx2", "d2u/dy2", "d2v/dx2", "d2v/dy2",
        "d2u/dxdy", "d2v/dxdy",
        "(u.grad)u", "(u.grad)v",
    ]

    coeffs_u = np.zeros(len(vel_features))
    coeffs_u[10] = nu    # d2u/dx2
    coeffs_u[11] = nu    # d2u/dy2
    coeffs_u[16] = -1.0  # (u.grad)u

    eq_u = DiscoveredPDE(
        coefficients=coeffs_u,
        active_terms=[10, 11, 16],
        feature_names=vel_features,
        component_name="u",
        method="stlsq",
        r_squared=0.998,
    )

    coeffs_v = np.zeros(len(vel_features))
    coeffs_v[12] = nu
    coeffs_v[13] = nu
    coeffs_v[17] = -1.0

    eq_v = DiscoveredPDE(
        coefficients=coeffs_v,
        active_terms=[12, 13, 17],
        feature_names=vel_features,
        component_name="v",
        method="stlsq",
        r_squared=0.998,
    )

    # Tiny config for CPU
    config = ValidationConfig(
        hidden_dim=64,
        num_layers=3,
        omega_0=10.0,
        learning_rate=1e-3,
        num_iterations=50,
        num_collocation=200,
        lambda_data=10.0,
        lambda_pde=1.0,
        lambda_bc=0.1,
    )

    validator = PipelineValidator(
        config=config,
        equations=[eq_u, eq_v],
        spatial_dim=2,
        holdout_fraction=0.2,
        device="cpu",
    )

    print("  Running PipelineValidator.validate()...")
    report = validator.validate(
        velocity_field=velocity,
        grid_spacings=(dx, dx),
        dt=dt,
    )

    # Check report keys
    expected_keys = [
        "mse", "rmse", "relative_l2", "psnr", "correlation",
        "per_timestep", "energy_spectrum_error",
        "loss_history", "n_train_timesteps", "n_holdout_timesteps",
        "spatial_shape",
    ]
    for key in expected_keys:
        assert key in report, f"Missing key: {key}"
        print(f"    {key}: {report[key] if not isinstance(report[key], (list, dict)) else type(report[key]).__name__}")

    print(f"\n  Report summary:")
    print(f"    MSE:          {report['mse']:.6f}")
    print(f"    RMSE:         {report['rmse']:.6f}")
    print(f"    Relative L2:  {report['relative_l2']:.6f}")
    print(f"    PSNR:         {report['psnr']:.2f} dB")
    print(f"    Correlation:  {report['correlation']:.6f}")
    print(f"    Spectrum err: {report['energy_spectrum_error']:.6f}")
    print(f"    Train steps:  {report['n_train_timesteps']}")
    print(f"    Holdout steps:{report['n_holdout_timesteps']}")

    # JSON serializable
    report_json = json.dumps(report)
    print(f"\n  JSON serializable: OK ({len(report_json)} chars)")

    # Per-timestep metrics
    print(f"  Per-timestep metrics ({len(report['per_timestep'])} steps):")
    for step in report["per_timestep"][:3]:
        print(f"    t={step['t']:.4f}: rel_l2={step['relative_l2']:.4f}, "
              f"corr={step['correlation']:.4f}")

    print("  PASS\n")
    return True


# ======================================================================
# TEST 6: Vorticity-form PINN (the bug fix test)
# ======================================================================


def test_vorticity_pinn():
    print("=" * 60)
    print("TEST 6: Vorticity-form PINN training + prediction")
    print("=" * 60)

    from videopde.config import ValidationConfig
    from videopde.discovery.sindy import DiscoveredPDE
    from videopde.validation.pinn import ValidationPINN

    # Vorticity-form equation: domega/dt = -u*domega/dx - v*domega/dy + nu*Laplacian
    feature_names = [
        "1", "omega", "omega^2",
        "domega/dx", "domega/dy",
        "d2omega/dx2", "d2omega/dxdy", "d2omega/dy2",
        "u*domega/dx", "v*domega/dy",
    ]
    coeffs = np.zeros(len(feature_names))
    coeffs[5] = 0.01   # d2omega/dx2
    coeffs[7] = 0.01   # d2omega/dy2
    coeffs[8] = -1.0   # u*domega/dx
    coeffs[9] = -1.0   # v*domega/dy

    eq_omega = DiscoveredPDE(
        coefficients=coeffs,
        active_terms=[5, 7, 8, 9],
        feature_names=feature_names,
        component_name="omega",
        method="stlsq",
    )

    config = ValidationConfig(
        hidden_dim=32, num_layers=2, omega_0=10.0,
        learning_rate=1e-3,
        num_iterations=20, num_collocation=100,
        lambda_data=10.0, lambda_pde=1.0, lambda_bc=0.1,
    )

    domain_bounds = [(0.0, 1.0), (0.0, 1.0), (0.0, 0.2)]

    pinn = ValidationPINN(
        config=config,
        equations=[eq_omega],
        spatial_dim=2,
        domain_bounds=domain_bounds,
        device="cpu",
    )

    # Check attributes
    print(f"  D (equation components): {pinn.D}")
    print(f"  D_vel (velocity components): {pinn.D_vel}")
    print(f"  _output_names: {pinn._output_names}")
    print(f"  _vel_indices: {pinn._vel_indices}")
    assert pinn.D == 1, f"Expected D=1, got {pinn.D}"
    assert pinn.D_vel == 2, f"Expected D_vel=2, got {pinn.D_vel}"
    assert pinn._vel_indices == [1, 2], f"Expected [1,2], got {pinn._vel_indices}"
    assert pinn._output_names == ["omega", "u", "v", "p"]

    # IC: velocity field at t=0, shape (Nx, Ny, 2)
    Nx, Ny = 16, 16
    ic_field = np.random.randn(Nx, Ny, 2).astype(np.float32) * 0.1
    grid_x = np.linspace(0, 1, Nx)
    grid_y = np.linspace(0, 1, Ny)

    # Train — should NOT crash
    print("  Training vorticity-form PINN (20 iters)...")
    history = pinn.train(
        initial_field=ic_field,
        grid_coords=[grid_x, grid_y],
        n_iterations=20,
        n_collocation=100,
        n_ic=50,
    )
    assert not any(np.isnan(v) for v in history["total"]), "NaN in loss!"
    print(f"  Loss: {history['total'][0]:.4f} → {history['total'][-1]:.4f}")

    # predict_on_grid — should return velocity shape (*spatial, T, 2)
    test_times = np.array([0.0, 0.1])
    pred = pinn.predict_on_grid([grid_x, grid_y], test_times)
    print(f"  predict_on_grid shape: {pred.shape}  (expected ({Nx}, {Ny}, 2, 2))")
    assert pred.shape == (Nx, Ny, 2, 2), f"Expected ({Nx},{Ny},2,2), got {pred.shape}"
    assert np.isfinite(pred).all(), "Predictions contain NaN/Inf!"

    # predict — should return dict with omega, u, v, p
    import torch
    coords = torch.rand(10, 3)
    result = pinn.predict(coords)
    assert "omega" in result and "u" in result and "v" in result and "p" in result
    print(f"  predict keys: {list(result.keys())}")

    print("  PASS\n")
    return True


# ======================================================================
# Main
# ======================================================================


if __name__ == "__main__":
    tests = [
        ("TEST 1: SIREN architecture", test_siren_architecture),
        ("TEST 2: PDE residual", test_pde_residual),
        ("TEST 3: Mini training", test_mini_training),
        ("TEST 4: Validation metrics", test_validation_metrics),
        ("TEST 5: PipelineValidator", test_pipeline_validator),
        ("TEST 6: Vorticity PINN", test_vorticity_pinn),
    ]

    results = {}
    for name, fn in tests:
        try:
            ok = fn()
            results[name] = "PASS" if ok else "FAIL"
        except Exception:
            traceback.print_exc()
            results[name] = "FAIL"
            print(f"  FAIL\n")

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for name, status in results.items():
        print(f"  {status:6s}  {name}")
    n_pass = sum(1 for s in results.values() if s == "PASS")
    print(f"\n  {n_pass}/{len(results)} tests passed")
    sys.exit(0 if n_pass == len(results) else 1)
