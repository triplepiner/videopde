"""Physics-Informed Neural Network (PINN) for forward validation.

Uses a SIREN (Sinusoidal Representation Network) architecture to solve
the discovered PDE forward in time and compare against observed data.

The PINN is trained to satisfy:
1. Data loss: u_pred(x, t) ≈ u_obs(x, t) at observed points
2. PDE residual: discovered_pde(u_pred) ≈ 0 at collocation points
3. Boundary conditions: u_pred on boundaries

If the discovered PDE is correct, the PINN should accurately reproduce
the observed dynamics with low residual.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from videopde.config import ValidationConfig, DataConfig


class SirenLayer(nn.Module):
    """Single SIREN layer: Linear -> sin(omega * x).

    Uses special initialization for stable training:
    - First layer: W ~ Uniform(-1/n, 1/n)
    - Hidden layers: W ~ Uniform(-sqrt(6/n)/omega, sqrt(6/n)/omega)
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

        # TODO: Initialize weights:
        #   if is_first:
        #       W ~ Uniform(-1/in_features, 1/in_features)
        #   else:
        #       bound = sqrt(6 / in_features) / omega
        #       W ~ Uniform(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: sin(omega * Linear(x)).

        Args:
            x: (..., in_features) input tensor.

        Returns:
            (..., out_features) output tensor.
        """
        # TODO: return torch.sin(self.omega * self.linear(x))
        raise NotImplementedError


class PINN(nn.Module):
    """SIREN-based Physics-Informed Neural Network.

    Maps (x, y, [z], t) -> (u, v, [w]) velocity prediction.
    Spatial dimensionality determined by data_config.spatial_dim.
    """

    def __init__(self, data_config: DataConfig, validation_config: ValidationConfig) -> None:
        super().__init__()
        self.spatial_dim = data_config.spatial_dim
        self.input_dim = data_config.spatial_dim + 1  # spatial coords + time
        self.output_dim = data_config.spatial_dim  # velocity components

        # TODO: Build SIREN network:
        #   layers = [SirenLayer(input_dim, hidden_dim, omega_0, is_first=True)]
        #   for _ in range(num_layers - 1):
        #       layers.append(SirenLayer(hidden_dim, hidden_dim, omega_0))
        #   layers.append(nn.Linear(hidden_dim, output_dim))  # final linear, no sin
        #   self.network = nn.Sequential(*layers)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """Predict velocity at given spatiotemporal coordinates.

        Args:
            coords: (N, spatial_dim + 1) coordinates [x, y, (z), t].

        Returns:
            (N, spatial_dim) predicted velocity.
        """
        # TODO: return self.network(coords)
        raise NotImplementedError


class PINNTrainer:
    """Trains a PINN to validate discovered PDEs.

    The discovered PDE is encoded as a callable that takes the network
    and coordinates, computes the PDE residual using automatic differentiation.
    """

    def __init__(
        self,
        data_config: DataConfig,
        validation_config: ValidationConfig,
        model: PINN,
        pde_residual_fn: Callable[[PINN, torch.Tensor], torch.Tensor],
    ) -> None:
        """
        Args:
            data_config: Data configuration.
            validation_config: Validation configuration.
            model: The PINN model.
            pde_residual_fn: Function(model, coords) -> (N,) residual.
                Encodes the discovered PDE. Uses torch.autograd.grad to
                compute spatial/temporal derivatives of the network output.
        """
        self.data_config = data_config
        self.config = validation_config
        self.model = model
        self.pde_residual_fn = pde_residual_fn

        # TODO: Set up optimizer (Adam, config.learning_rate)
        # TODO: Set up collocation point sampler

    def train(
        self,
        observed_coords: torch.Tensor,
        observed_velocity: torch.Tensor,
    ) -> dict[str, list[float]]:
        """Train the PINN.

        Args:
            observed_coords: (N_obs, D+1) observed spatiotemporal points.
            observed_velocity: (N_obs, D) observed velocity values.

        Returns:
            Dict of loss curves: {'total', 'data', 'pde', 'bc'}.
        """
        # TODO: Implement PINN training loop:
        #   for iteration in range(num_iterations):
        #       1. Data loss: L_data = MSE(model(observed_coords), observed_velocity)
        #       2. Sample collocation points in domain
        #       3. PDE loss: L_pde = MSE(pde_residual_fn(model, collocation), 0)
        #       4. BC loss: L_bc = MSE(model(boundary_coords), boundary_values)
        #       5. Total: L = lambda_data*L_data + lambda_pde*L_pde + lambda_bc*L_bc
        #       6. Backward + step
        raise NotImplementedError

    def predict(self, coords: torch.Tensor) -> torch.Tensor:
        """Predict velocity at arbitrary spatiotemporal coordinates.

        Args:
            coords: (N, D+1) coordinates.

        Returns:
            (N, D) predicted velocity.
        """
        # TODO: model.eval(); return model(coords).detach()
        raise NotImplementedError
