"""Temporal deformation network for 4D Gaussian Splatting.

Maps (canonical Gaussian parameters, time t) -> parameter deltas,
enabling the static canonical Gaussians to represent dynamic scenes.

Architecture: MLP with positional encoding on time, conditioned on
per-Gaussian features.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from videopde.config import ReconstructionConfig


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for scalar inputs (time).

    Encodes scalar t into [sin(2^0 * pi * t), cos(2^0 * pi * t), ...,
                           sin(2^(L-1) * pi * t), cos(2^(L-1) * pi * t)]
    """

    def __init__(self, num_frequencies: int = 10) -> None:
        super().__init__()
        self.num_frequencies = num_frequencies
        # TODO: Register frequency bands as a buffer:
        #   freqs = 2^(torch.arange(num_frequencies)) * pi

    @property
    def output_dim(self) -> int:
        """Dimensionality of the encoded output."""
        return 2 * self.num_frequencies + 1  # sin + cos + original

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Encode scalar time values.

        Args:
            t: (...,) or (..., 1) time tensor.

        Returns:
            (..., 2*num_frequencies + 1) encoded tensor.
        """
        # TODO: Implement positional encoding:
        #   1. Ensure t has shape (..., 1)
        #   2. Compute sin(freqs * t) and cos(freqs * t)
        #   3. Concatenate [t, sin_terms, cos_terms] along last dim
        raise NotImplementedError


class DeformationNetwork(nn.Module):
    """MLP that predicts per-Gaussian deformations conditioned on time.

    Input: (N, D_canonical + D_time_enc) where D_canonical is the
           concatenation of canonical position (3) + features
    Output: (N, D_delta) deltas for means (3), scales (3), rotations (4)
    """

    def __init__(self, config: ReconstructionConfig) -> None:
        super().__init__()
        self.config = config

        # TODO: Build the deformation MLP:
        #   - Input dim: 3 (position) + positional_encoding.output_dim (time)
        #   - Hidden layers: config.deformation_num_layers x config.deformation_hidden_dim
        #   - Activation: ReLU (with skip connection at the midpoint layer)
        #   - Output heads:
        #       delta_means: Linear -> (N, 3), no activation
        #       delta_scales: Linear -> (N, 3), no activation (added to log-scales)
        #       delta_rotations: Linear -> (N, 4), no activation (added to quaternions)
        #   - Initialize output layers with small weights (std=1e-4) for near-identity start

        self.time_encoding = PositionalEncoding(num_frequencies=10)

    def forward(
        self,
        canonical_positions: torch.Tensor,
        time: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Predict deformation deltas for each Gaussian at time t.

        Args:
            canonical_positions: (N, 3) canonical Gaussian centers.
            time: Scalar or (1,) time value, broadcast to all Gaussians.

        Returns:
            Dict with 'delta_means' (N, 3), 'delta_scales' (N, 3),
            'delta_rotations' (N, 4).
        """
        # TODO: Implement forward pass:
        #   1. Encode time: t_enc = self.time_encoding(time)  -> (1, D_time)
        #   2. Expand t_enc to (N, D_time)
        #   3. Concatenate: x = [canonical_positions, t_enc]  -> (N, 3 + D_time)
        #   4. Pass through MLP with skip connection
        #   5. Split output into delta_means, delta_scales, delta_rotations
        raise NotImplementedError
