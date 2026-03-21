"""Physics-Informed Neural Network (PINN) for forward validation.

Uses a SIREN (Sinusoidal Representation Network) architecture to solve
the discovered PDE forward in time and compare against observed data.

The PINN is trained to satisfy:
1. PDE residual: discovered_pde(u_pred) ≈ 0 at collocation points
2. Initial condition: u_pred(x, 0) ≈ u_observed(x, 0)
3. Divergence-free: ∇·u ≈ 0 (for incompressible flows)

If the discovered PDE is correct, the PINN should accurately reproduce
the observed dynamics with low residual.

SIREN initialization follows Sitzmann et al. (2020):
- First layer weights: Uniform(-1/d_in, 1/d_in), scaled by omega_0
- Hidden layer weights: Uniform(-sqrt(6/n)/omega, sqrt(6/n)/omega)
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn

if TYPE_CHECKING:
    from videopde.config import ValidationConfig
    from videopde.discovery.sindy import DiscoveredPDE


# ======================================================================
# SIREN layers
# ======================================================================


class SirenLayer(nn.Module):
    """Single SIREN layer: Linear → sin(omega * x).

    Uses special initialization from Sitzmann et al. (2020) for
    stable training of sinusoidal networks.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        omega: float = 30.0,
        is_first: bool = False,
    ) -> None:
        super().__init__()
        self.omega = omega
        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features)
        self._init_weights()

    def _init_weights(self) -> None:
        n = self.linear.in_features
        with torch.no_grad():
            if self.is_first:
                bound = 1.0 / n
                self.linear.weight.uniform_(-bound, bound)
            else:
                bound = math.sqrt(6.0 / n) / self.omega
                self.linear.weight.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega * self.linear(x))


class SirenNetwork(nn.Module):
    """Full SIREN network: multiple SirenLayers + final linear output.

    Maps (x, y, [z], t) → (u, v, [w], p) for velocity + pressure.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        hidden_dim: int = 256,
        num_layers: int = 5,
        omega_0: float = 30.0,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out

        layers: list[nn.Module] = []
        # First layer
        layers.append(SirenLayer(d_in, hidden_dim, omega_0, is_first=True))
        # Hidden layers
        for _ in range(num_layers - 1):
            layers.append(SirenLayer(hidden_dim, hidden_dim, omega_0))
        self.hidden = nn.Sequential(*layers)

        # Final linear layer (no sine activation)
        self.output_layer = nn.Linear(hidden_dim, d_out)
        # Initialize final layer with small weights
        with torch.no_grad():
            bound = math.sqrt(6.0 / hidden_dim) / omega_0
            self.output_layer.weight.uniform_(-bound, bound)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            coords: (N, d_in) input coordinates.

        Returns:
            (N, d_out) output values.
        """
        return self.output_layer(self.hidden(coords))


# ======================================================================
# Automatic differentiation helpers
# ======================================================================


def _grad(
    y: torch.Tensor,
    x: torch.Tensor,
    component: int | None = None,
) -> torch.Tensor:
    """Compute dy/dx (or dy_component/dx) via autograd.

    Args:
        y: (N, D) or (N,) output tensor.
        x: (N, d_in) input tensor (must have requires_grad=True).
        component: If y is (N, D), which component to differentiate.

    Returns:
        (N, d_in) gradient tensor.
    """
    if component is not None:
        y_scalar = y[:, component].sum()
    else:
        y_scalar = y.sum()

    grad = torch.autograd.grad(
        y_scalar,
        x,
        create_graph=True,
        retain_graph=True,
    )[0]
    return grad


def _detect_auxiliary_fields(
    equations: list,
    comp_names: list[str],
) -> list[str]:
    """Find field names referenced in equations but not among components.

    For vorticity-form equations like 'u*domega/dx', the term references
    'u' which isn't an equation component ('omega' is). Returns ['u','v'].
    """
    referenced: set[str] = set()
    for eq in equations:
        for idx in eq.active_terms:
            name = eq.feature_names[idx]
            # Product terms: 'u*domega/dx' → first part is 'u'
            if "*" in name:
                first = name.split("*", 1)[0]
                if first not in comp_names and not first.startswith("d"):
                    referenced.add(first)
            # Advection terms: '(u.grad)omega' references u,v implicitly
            # handled by _evaluate_term via comp_names passed to residual_fn
    # Sort for deterministic output order
    return sorted(referenced)


# ======================================================================
# ValidationPINN
# ======================================================================


class ValidationPINN:
    """PINN validator for discovered PDEs.

    Trains a SIREN to satisfy the discovered PDE and initial conditions,
    then predicts velocity on held-out timesteps for comparison.

    Args:
        config: Validation configuration.
        equations: List of DiscoveredPDE (one per velocity component).
        spatial_dim: Spatial dimensionality (2 or 3).
        domain_bounds: ((x_min, x_max), (y_min, y_max), ..., (t_min, t_max)).
        device: Torch device.
    """

    def __init__(
        self,
        config: ValidationConfig,
        equations: list[DiscoveredPDE],
        spatial_dim: int,
        domain_bounds: list[tuple[float, float]],
        device: torch.device | str = "cpu",
    ) -> None:
        self.config = config
        self.equations = equations
        self.spatial_dim = spatial_dim
        self.domain_bounds = domain_bounds
        self.device = torch.device(device)

        self.D = len(equations)  # number of equation components
        d_in = spatial_dim + 1   # (x, y, [z], t)

        # Detect auxiliary fields needed by the equations but not among
        # equation components (e.g., 'u','v' in vorticity-form advection
        # terms like 'u*domega/dx').
        comp_names = [eq.component_name for eq in equations]
        self._aux_fields = _detect_auxiliary_fields(equations, comp_names)
        self._comp_names = comp_names

        # Network outputs: equation components + auxiliary fields + pressure
        self._output_names = comp_names + self._aux_fields + ["p"]
        d_out = len(self._output_names)

        # Velocity output indices: which network outputs are velocity (u,v,[w])
        # for IC matching and prediction comparison against ground truth.
        # For vorticity-form equations, u/v/w are auxiliary fields detected
        # from advection terms. If not present (e.g. pure diffusion test),
        # fall back to equation components.
        vel_names = ["u", "v", "w"][:spatial_dim]
        self._vel_indices = [
            self._output_names.index(vn)
            for vn in vel_names
            if vn in self._output_names
        ]
        if not self._vel_indices:
            # Fallback: use equation components for IC/prediction
            self._vel_indices = list(range(self.D))
        self.D_vel = len(self._vel_indices)

        self.network = SirenNetwork(
            d_in=d_in,
            d_out=d_out,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            omega_0=config.omega_0,
        ).to(self.device)

        # Build the residual function from discovered equations
        from videopde.discovery.symbolic import SymbolicOutput
        sym = SymbolicOutput(equations, spatial_dim=spatial_dim)
        self._pinn_residual_fn = sym.to_pinn_residual()

        self.loss_history: dict[str, list[float]] = {
            "total": [], "pde": [], "ic": [], "div": [],
        }

    # ------------------------------------------------------------------
    # Core: compute PDE residual via autograd
    # ------------------------------------------------------------------

    def compute_pde_residual(
        self, coords: torch.Tensor
    ) -> list[torch.Tensor]:
        """Compute PDE residual at given coordinates via autograd.

        1. Forward pass → velocity + pressure
        2. Compute all derivatives via torch.autograd.grad
        3. Assemble into fields dict
        4. Evaluate discovered PDE residual

        Args:
            coords: (N, d_in) spatiotemporal coordinates with requires_grad.

        Returns:
            List of D residual tensors, each (N,).
        """
        coords = coords.requires_grad_(True)
        output = self.network(coords)  # (N, n_outputs)

        axis_names = ["x", "y", "z"][:self.spatial_dim]

        # Build fields dict for the symbolic residual function.
        # Map each output channel to its name.
        fields: dict[str, torch.Tensor] = {}
        for out_idx, name in enumerate(self._output_names):
            if name == "p":
                continue  # pressure not needed in residual
            fields[name] = output[:, out_idx]

        # Compute derivatives for equation components (need time + spatial derivs)
        # and auxiliary fields (only need spatial derivs for product terms).
        all_field_names = self._comp_names + self._aux_fields
        for out_idx, fname in enumerate(all_field_names):
            u_d = output[:, out_idx]

            grad_u_d = torch.autograd.grad(
                u_d, coords, grad_outputs=torch.ones_like(u_d),
                create_graph=True, retain_graph=True,
            )[0]  # (N, d_in)

            # Time derivative (only for equation components)
            if fname in self._comp_names:
                fields[f"d{fname}_dt"] = grad_u_d[:, self.spatial_dim]

            # Spatial first derivatives
            for ax_idx, ax in enumerate(axis_names):
                fields[f"d{fname}_d{ax}"] = grad_u_d[:, ax_idx]

            # Second spatial derivatives
            for ax_idx, ax in enumerate(axis_names):
                first_deriv = grad_u_d[:, ax_idx]
                grad2 = torch.autograd.grad(
                    first_deriv, coords,
                    grad_outputs=torch.ones_like(first_deriv),
                    create_graph=True, retain_graph=True,
                )[0]  # (N, d_in)

                fields[f"d2{fname}_d{ax}2"] = grad2[:, ax_idx]

                for ax_idx2 in range(ax_idx + 1, self.spatial_dim):
                    ax2 = axis_names[ax_idx2]
                    fields[f"d2{fname}_d{ax}d{ax2}"] = grad2[:, ax_idx2]

        # Evaluate the discovered PDE residual
        residuals = self._pinn_residual_fn(fields)
        return residuals

    def compute_divergence(
        self, coords: torch.Tensor
    ) -> torch.Tensor:
        """Compute divergence ∇·u for incompressibility penalty.

        Args:
            coords: (N, d_in) coordinates with requires_grad.

        Returns:
            (N,) divergence values.
        """
        coords = coords.requires_grad_(True)
        output = self.network(coords)

        # For divergence, use auxiliary velocity fields (u,v) if present,
        # otherwise use equation components.
        vel_names = ["u", "v", "w"][:self.spatial_dim]
        div = torch.zeros(coords.shape[0], device=self.device)
        for d_idx, vname in enumerate(vel_names):
            if vname in self._output_names:
                out_idx = self._output_names.index(vname)
                u_d = output[:, out_idx]
                grad_u_d = torch.autograd.grad(
                    u_d, coords, grad_outputs=torch.ones_like(u_d),
                    create_graph=True, retain_graph=True,
                )[0]
                div = div + grad_u_d[:, d_idx]  # du/dx + dv/dy + ...

        return div

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def _sample_collocation(self, n: int) -> torch.Tensor:
        """Sample random collocation points in the domain.

        Returns:
            (n, d_in) coordinates uniformly sampled in domain_bounds.
        """
        coords = torch.zeros(n, self.spatial_dim + 1, device=self.device)
        for dim_i, (lo, hi) in enumerate(self.domain_bounds):
            coords[:, dim_i] = torch.rand(n, device=self.device) * (hi - lo) + lo
        return coords

    def _sample_collocation_adaptive(
        self,
        n: int,
        prev_coords: torch.Tensor | None,
        prev_residuals: torch.Tensor | None,
        oversample_fraction: float = 0.3,
    ) -> torch.Tensor:
        """Sample collocation points biased toward high-residual regions.

        Args:
            n: Total number of points.
            prev_coords: Previous collocation coordinates.
            prev_residuals: Previous residual magnitudes.
            oversample_fraction: Fraction of points to oversample near
                high-residual regions.

        Returns:
            (n, d_in) coordinates.
        """
        if prev_coords is None or prev_residuals is None:
            return self._sample_collocation(n)

        n_adaptive = int(n * oversample_fraction)
        n_uniform = n - n_adaptive

        # Uniform samples
        uniform = self._sample_collocation(n_uniform)

        # Adaptive: resample near high-residual points with noise
        weights = prev_residuals.abs()
        weights = weights / (weights.sum() + 1e-10)
        indices = torch.multinomial(weights, n_adaptive, replacement=True)
        centers = prev_coords[indices]

        # Add small noise to avoid exact repetition
        noise_scale = 0.05
        noise = torch.zeros_like(centers)
        for dim_i, (lo, hi) in enumerate(self.domain_bounds):
            noise[:, dim_i] = torch.randn(n_adaptive, device=self.device) * noise_scale * (hi - lo)
        adaptive = (centers + noise).clamp(
            min=torch.tensor([lo for lo, _ in self.domain_bounds], device=self.device),
            max=torch.tensor([hi for _, hi in self.domain_bounds], device=self.device),
        )

        return torch.cat([uniform, adaptive], dim=0)

    def _sample_ic(
        self, n: int
    ) -> torch.Tensor:
        """Sample points at t=0 (initial condition).

        Returns:
            (n, d_in) coordinates with t = t_min.
        """
        coords = self._sample_collocation(n)
        t_min = self.domain_bounds[-1][0]
        coords[:, -1] = t_min
        return coords

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        initial_field: np.ndarray,
        grid_coords: list[np.ndarray],
        n_iterations: int | None = None,
        n_collocation: int | None = None,
        n_ic: int = 2000,
        adaptive_interval: int = 500,
    ) -> dict[str, list[float]]:
        """Train the PINN.

        Args:
            initial_field: (*spatial, D) velocity at t=0.
            grid_coords: List of 1D arrays for each spatial axis.
            n_iterations: Override config.num_iterations.
            n_collocation: Override config.num_collocation.
            n_ic: Number of IC points per batch.
            adaptive_interval: Re-sample collocation every N iterations.

        Returns:
            Dict of loss curves.
        """
        n_iterations = n_iterations or self.config.num_iterations
        n_collocation = n_collocation or self.config.num_collocation

        # Prepare IC data: meshgrid of spatial coords at t=0
        ic_data = self._prepare_ic_data(initial_field, grid_coords)

        optimizer = torch.optim.Adam(
            self.network.parameters(), lr=self.config.learning_rate
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=max(1, n_iterations // 4), T_mult=2
        )

        self.network.train()

        prev_colloc_coords: torch.Tensor | None = None
        prev_residual_mag: torch.Tensor | None = None

        for it in range(n_iterations):
            optimizer.zero_grad()

            # --- PDE residual loss ---
            if it % adaptive_interval == 0:
                colloc = self._sample_collocation_adaptive(
                    n_collocation, prev_colloc_coords, prev_residual_mag
                )
            residuals = self.compute_pde_residual(colloc)
            pde_loss = sum(
                torch.mean(r ** 2) for r in residuals
            ) / len(residuals)

            # Store for adaptive sampling
            with torch.no_grad():
                residual_mag = sum(r.abs() for r in residuals) / len(residuals)
                prev_colloc_coords = colloc.detach()
                prev_residual_mag = residual_mag.detach()

            # --- IC loss ---
            ic_coords, ic_targets = self._sample_ic_batch(ic_data, n_ic)
            ic_pred = self.network(ic_coords)[:, self._vel_indices]
            ic_loss = torch.mean((ic_pred - ic_targets) ** 2)

            # --- Divergence loss ---
            div_coords = self._sample_collocation(min(n_collocation, 2000))
            div = self.compute_divergence(div_coords)
            div_loss = torch.mean(div ** 2)

            # --- Total ---
            total = (
                self.config.lambda_pde * pde_loss
                + self.config.lambda_data * ic_loss
                + self.config.lambda_bc * div_loss
            )

            total.backward()
            optimizer.step()
            scheduler.step()

            # Record
            self.loss_history["total"].append(float(total.detach()))
            self.loss_history["pde"].append(float(pde_loss.detach()))
            self.loss_history["ic"].append(float(ic_loss.detach()))
            self.loss_history["div"].append(float(div_loss.detach()))

            if it % 1000 == 0 or it == n_iterations - 1:
                print(
                    f"  [PINN] iter {it:5d}/{n_iterations}  "
                    f"total={float(total.detach()):.6f}  pde={float(pde_loss.detach()):.6f}  "
                    f"ic={float(ic_loss.detach()):.6f}  div={float(div_loss.detach()):.6f}"
                )

        return self.loss_history

    def _prepare_ic_data(
        self,
        initial_field: np.ndarray,
        grid_coords: list[np.ndarray],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Flatten IC field into (coords, targets) tensors.

        Args:
            initial_field: (*spatial, D) velocity at t=0.
            grid_coords: List of 1D coord arrays per spatial axis.

        Returns:
            (N_ic, d_in) coords and (N_ic, D) targets.
        """
        meshes = np.meshgrid(*grid_coords, indexing="ij")
        flat_coords = np.stack(
            [m.ravel() for m in meshes], axis=-1
        )  # (N, spatial_dim)

        # Add t=0 column
        t_min = self.domain_bounds[-1][0]
        t_col = np.full((flat_coords.shape[0], 1), t_min)
        coords_np = np.concatenate([flat_coords, t_col], axis=-1)

        # Flatten velocity
        targets_np = initial_field.reshape(-1, self.D_vel)

        coords_t = torch.tensor(coords_np, dtype=torch.float32, device=self.device)
        targets_t = torch.tensor(targets_np, dtype=torch.float32, device=self.device)
        return coords_t, targets_t

    def _sample_ic_batch(
        self,
        ic_data: tuple[torch.Tensor, torch.Tensor],
        n: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Random subsample from IC data."""
        coords, targets = ic_data
        N = coords.shape[0]
        idx = torch.randint(N, (min(n, N),), device=self.device)
        return coords[idx], targets[idx]

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict(self, coords: torch.Tensor) -> dict[str, torch.Tensor]:
        """Predict velocity at arbitrary coordinates.

        Args:
            coords: (N, d_in) spatiotemporal coordinates.

        Returns:
            Dict with component names as keys, (N,) tensors as values.
        """
        self.network.eval()
        coords = coords.to(self.device)
        output = self.network(coords)

        result = {}
        for out_idx, name in enumerate(self._output_names):
            result[name] = output[:, out_idx].cpu()
        return result

    @torch.no_grad()
    def predict_on_grid(
        self,
        grid_coords: list[np.ndarray],
        timestamps: np.ndarray,
    ) -> np.ndarray:
        """Evaluate PINN on a regular spatiotemporal grid.

        Args:
            grid_coords: List of 1D coordinate arrays per spatial axis.
            timestamps: 1D array of time values.

        Returns:
            (*spatial, T, D) velocity array.
        """
        self.network.eval()
        spatial_shape = tuple(len(c) for c in grid_coords)
        T = len(timestamps)

        # Build full coordinate grid
        all_coords = grid_coords + [timestamps]
        meshes = np.meshgrid(*all_coords, indexing="ij")
        flat = np.stack([m.ravel() for m in meshes], axis=-1)  # (N_total, d_in)

        # Predict in chunks to avoid OOM
        chunk_size = 8192
        N = flat.shape[0]
        outputs = []
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            coords_t = torch.tensor(
                flat[start:end], dtype=torch.float32, device=self.device
            )
            out = self.network(coords_t)[:, self._vel_indices].cpu().numpy()
            outputs.append(out)

        all_out = np.concatenate(outputs, axis=0)  # (N_total, D)
        return all_out.reshape(*spatial_shape, T, self.D_vel)
