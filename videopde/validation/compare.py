"""Comparison metrics and pipeline validation for PINN forward checking.

Provides:
    ValidationMetrics — standard error metrics (MSE, RMSE, relative L2,
        PSNR, structure accuracy, coefficient error).
    PipelineValidator — end-to-end validator that trains a PINN on the
        discovered PDE and compares against held-out ground truth.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from videopde.config import ValidationConfig
    from videopde.discovery.sindy import DiscoveredPDE


# ======================================================================
# Metric functions
# ======================================================================


class ValidationMetrics:
    """Standard validation metrics for comparing predicted and GT fields.

    All methods accept numpy arrays or torch tensors and return floats.
    """

    @staticmethod
    def mse(predicted: np.ndarray, ground_truth: np.ndarray) -> float:
        """Mean squared error."""
        return float(np.mean((predicted - ground_truth) ** 2))

    @staticmethod
    def rmse(predicted: np.ndarray, ground_truth: np.ndarray) -> float:
        """Root mean squared error."""
        return float(np.sqrt(np.mean((predicted - ground_truth) ** 2)))

    @staticmethod
    def relative_l2_error(
        predicted: np.ndarray, ground_truth: np.ndarray
    ) -> float:
        """Relative L2 error: ||pred - gt||_2 / ||gt||_2."""
        diff_norm = float(np.linalg.norm(predicted.ravel() - ground_truth.ravel()))
        gt_norm = float(np.linalg.norm(ground_truth.ravel()))
        return diff_norm / (gt_norm + 1e-10)

    @staticmethod
    def psnr(
        predicted: np.ndarray,
        ground_truth: np.ndarray,
        data_range: float | None = None,
    ) -> float:
        """Peak signal-to-noise ratio.

        Args:
            predicted: Predicted field.
            ground_truth: Ground truth field.
            data_range: Max - min of the data. If None, computed from GT.

        Returns:
            PSNR in dB.
        """
        mse_val = float(np.mean((predicted - ground_truth) ** 2))
        if mse_val < 1e-15:
            return float("inf")
        if data_range is None:
            data_range = float(ground_truth.max() - ground_truth.min())
        return float(10.0 * np.log10(data_range**2 / mse_val))

    @staticmethod
    def correlation(
        predicted: np.ndarray, ground_truth: np.ndarray
    ) -> float:
        """Pearson correlation coefficient."""
        p = predicted.ravel().astype(np.float64)
        g = ground_truth.ravel().astype(np.float64)
        p = p - p.mean()
        g = g - g.mean()
        denom = np.linalg.norm(p) * np.linalg.norm(g)
        if denom < 1e-15:
            return 0.0
        return float(np.dot(p, g) / denom)

    @staticmethod
    def structure_accuracy(
        equations: list[DiscoveredPDE],
        gt_terms: dict[str, dict[str, float]],
    ) -> dict[str, float]:
        """Precision, recall, F1 of discovered vs true PDE terms.

        Args:
            equations: List of discovered equations.
            gt_terms: Ground truth: {eq_label: {term: coeff}}.

        Returns:
            Dict with 'precision', 'recall', 'f1'.
        """
        total_tp = 0
        total_fp = 0
        total_fn = 0

        for eq in equations:
            cname = eq.component_name
            label = f"d{cname}/dt"
            gt = gt_terms.get(label, {})
            gt_set = set(gt.keys())
            disc_set = {eq.feature_names[i] for i in eq.active_terms}

            total_tp += len(gt_set & disc_set)
            total_fp += len(disc_set - gt_set)
            total_fn += len(gt_set - disc_set)

        prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        return {"precision": prec, "recall": rec, "f1": f1}

    @staticmethod
    def coefficient_error(
        equations: list[DiscoveredPDE],
        gt_terms: dict[str, dict[str, float]],
    ) -> dict[str, dict[str, float]]:
        """Per-term relative coefficient error for true positives.

        Returns:
            {eq_label: {term_name: relative_error}}.
        """
        result: dict[str, dict[str, float]] = {}
        for eq in equations:
            cname = eq.component_name
            label = f"d{cname}/dt"
            gt = gt_terms.get(label, {})
            per_term: dict[str, float] = {}
            for term, gt_val in gt.items():
                if term in eq.feature_names:
                    idx = eq.feature_names.index(term)
                    pred_val = float(eq.coefficients[idx])
                    if abs(gt_val) > 1e-12:
                        per_term[term] = abs(pred_val - gt_val) / abs(gt_val)
                    else:
                        per_term[term] = abs(pred_val)
            result[label] = per_term
        return result

    @staticmethod
    def energy_spectrum(
        velocity_field: np.ndarray,
        dx: tuple[float, ...],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Kinetic energy spectrum E(k) via FFT.

        E(k) = 0.5 * Σ_{|k'|∈[k, k+dk)} |û(k')|²

        Dimension-agnostic: bins into radial rings (2D) or spherical
        shells (3D) based on the input field's spatial shape.

        Args:
            velocity_field: (*spatial, D) velocity field at one timestep.
            dx: Grid spacing per spatial dimension.

        Returns:
            (wavenumbers, spectrum) arrays.
        """
        spatial_shape = velocity_field.shape[:-1]
        D = velocity_field.shape[-1]
        ndim = len(spatial_shape)

        # Compute total spectral energy
        total_power = np.zeros(spatial_shape)
        for d in range(D):
            u_hat = np.fft.fftn(velocity_field[..., d])
            total_power = total_power + 0.5 * np.abs(u_hat) ** 2

        # Wavenumber magnitudes
        freq_arrays = [
            np.fft.fftfreq(n, d=dx_i) for n, dx_i in zip(spatial_shape, dx)
        ]
        meshes = np.meshgrid(*freq_arrays, indexing="ij")
        k_mag = np.sqrt(sum(m**2 for m in meshes))

        # Bin into radial shells
        k_max = k_mag.max()
        dk = 1.0 / max(n * d for n, d in zip(spatial_shape, dx))
        k_bins = np.arange(0, k_max + dk, dk)
        spectrum = np.zeros(len(k_bins) - 1)
        for i in range(len(k_bins) - 1):
            mask = (k_mag >= k_bins[i]) & (k_mag < k_bins[i + 1])
            spectrum[i] = total_power[mask].sum()

        k_centers = 0.5 * (k_bins[:-1] + k_bins[1:])
        return k_centers, spectrum


# ======================================================================
# Pointwise helpers (torch-compatible)
# ======================================================================


def relative_l2_error(
    predicted: torch.Tensor,
    ground_truth: torch.Tensor,
) -> float:
    """Relative L2 error (torch tensors)."""
    diff = (predicted - ground_truth).float()
    gt = ground_truth.float()
    return float(diff.norm() / (gt.norm() + 1e-8))


def pointwise_error(
    predicted: torch.Tensor,
    ground_truth: torch.Tensor,
) -> torch.Tensor:
    """Pointwise error magnitude: ||pred - gt|| along last dim."""
    return (predicted - ground_truth).norm(dim=-1)


def correlation_coefficient(
    predicted: torch.Tensor,
    ground_truth: torch.Tensor,
) -> float:
    """Pearson correlation (torch tensors)."""
    p = predicted.flatten().float()
    g = ground_truth.flatten().float()
    p = p - p.mean()
    g = g - g.mean()
    denom = p.norm() * g.norm()
    if denom < 1e-8:
        return 0.0
    return float((p @ g) / denom)


# ======================================================================
# PipelineValidator
# ======================================================================


class PipelineValidator:
    """End-to-end validation: train PINN on discovered PDE, compare to GT.

    Splits time dimension into training (IC) and holdout (validation).
    Trains a PINN, predicts on held-out timesteps, computes metrics.

    Args:
        config: Validation configuration.
        equations: Discovered PDE equations.
        spatial_dim: Spatial dimensionality.
        holdout_fraction: Fraction of timesteps held out for validation.
        device: Torch device.
    """

    def __init__(
        self,
        config: ValidationConfig,
        equations: list[DiscoveredPDE],
        spatial_dim: int = 2,
        holdout_fraction: float = 0.2,
        device: str = "cpu",
    ) -> None:
        self.config = config
        self.equations = equations
        self.spatial_dim = spatial_dim
        self.holdout_fraction = holdout_fraction
        self.device = device

    def validate(
        self,
        velocity_field: np.ndarray,
        grid_spacings: tuple[float, ...],
        dt: float,
    ) -> dict:
        """Run full validation pipeline.

        Args:
            velocity_field: (*spatial, T, D) ground-truth velocity.
            grid_spacings: Spatial grid spacing per dimension.
            dt: Time step.

        Returns:
            JSON-serializable report dict with all metrics and loss curves.
        """
        spatial_shape = velocity_field.shape[:self.spatial_dim]
        T = velocity_field.shape[self.spatial_dim]
        D = velocity_field.shape[-1]

        # Time split
        n_train = max(1, int(T * (1.0 - self.holdout_fraction)))
        train_field = velocity_field[..., :n_train, :]
        holdout_field = velocity_field[..., n_train:, :]
        n_holdout = T - n_train

        if n_holdout < 1:
            raise ValueError(
                f"Not enough timesteps for holdout: T={T}, "
                f"holdout_fraction={self.holdout_fraction}"
            )

        # Domain bounds
        domain_bounds: list[tuple[float, float]] = []
        grid_coords: list[np.ndarray] = []
        for dim_i, (n, dx) in enumerate(zip(spatial_shape, grid_spacings)):
            domain_bounds.append((0.0, n * dx))
            grid_coords.append(np.linspace(0.5 * dx, (n - 0.5) * dx, n))
        t_max = T * dt
        domain_bounds.append((0.0, t_max))

        # Build and train PINN
        from videopde.validation.pinn import ValidationPINN

        pinn = ValidationPINN(
            config=self.config,
            equations=self.equations,
            spatial_dim=self.spatial_dim,
            domain_bounds=domain_bounds,
            device=self.device,
        )

        # IC: velocity at t=0
        ic_field = velocity_field[..., 0, :]  # (*spatial, D)

        print(f"Training PINN: {self.config.num_iterations} iterations, "
              f"device={self.device}")
        loss_history = pinn.train(
            initial_field=ic_field,
            grid_coords=grid_coords,
        )

        # Predict on holdout timesteps
        holdout_times = np.array([
            (n_train + i) * dt for i in range(n_holdout)
        ])
        pred_field = pinn.predict_on_grid(grid_coords, holdout_times)
        # pred_field: (*spatial, n_holdout, D)

        # Compute metrics
        metrics = ValidationMetrics()
        report: dict = {}

        report["mse"] = metrics.mse(pred_field, holdout_field)
        report["rmse"] = metrics.rmse(pred_field, holdout_field)
        report["relative_l2"] = metrics.relative_l2_error(pred_field, holdout_field)
        report["psnr"] = metrics.psnr(pred_field, holdout_field)
        report["correlation"] = metrics.correlation(pred_field, holdout_field)

        # Per-timestep metrics
        per_step: list[dict[str, float]] = []
        for t_idx in range(n_holdout):
            slc_pred = pred_field[..., t_idx, :]
            slc_gt = holdout_field[..., t_idx, :]
            per_step.append({
                "t": float(holdout_times[t_idx]),
                "relative_l2": metrics.relative_l2_error(slc_pred, slc_gt),
                "correlation": metrics.correlation(slc_pred, slc_gt),
            })
        report["per_timestep"] = per_step

        # Energy spectrum comparison at first holdout step
        if n_holdout > 0:
            pred_t0 = pred_field[..., 0, :]
            gt_t0 = holdout_field[..., 0, :]
            k_pred, E_pred = metrics.energy_spectrum(pred_t0, grid_spacings)
            k_gt, E_gt = metrics.energy_spectrum(gt_t0, grid_spacings)
            # Relative L2 of spectrum
            report["energy_spectrum_error"] = float(
                np.linalg.norm(E_pred - E_gt) / (np.linalg.norm(E_gt) + 1e-10)
            )

        # Loss curves
        report["loss_history"] = {
            k: [float(v) for v in vals]
            for k, vals in loss_history.items()
        }

        # Training info
        report["n_train_timesteps"] = n_train
        report["n_holdout_timesteps"] = n_holdout
        report["spatial_shape"] = list(spatial_shape)

        return report


def validation_report(
    predicted: torch.Tensor | np.ndarray,
    ground_truth: torch.Tensor | np.ndarray,
    dx: tuple[float, ...],
) -> dict[str, float]:
    """Quick validation report (backwards-compatible standalone function).

    Args:
        predicted: (T, *spatial, D) predicted velocity sequence.
        ground_truth: (T, *spatial, D) ground-truth velocity sequence.
        dx: Grid spacing per dimension.

    Returns:
        Dict with 'rel_l2', 'correlation', 'mse', 'psnr'.
    """
    if isinstance(predicted, torch.Tensor):
        predicted = predicted.numpy()
    if isinstance(ground_truth, torch.Tensor):
        ground_truth = ground_truth.numpy()

    m = ValidationMetrics()
    return {
        "rel_l2": m.relative_l2_error(predicted, ground_truth),
        "correlation": m.correlation(predicted, ground_truth),
        "mse": m.mse(predicted, ground_truth),
        "psnr": m.psnr(predicted, ground_truth),
    }
