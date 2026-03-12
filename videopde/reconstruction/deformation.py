"""Temporal deformation network for 4D Gaussian Splatting.

Maps (canonical Gaussian positions, time t) -> per-Gaussian parameter deltas,
enabling a static set of canonical Gaussians to represent a dynamic scene.

Architecture:
    1. Sinusoidal positional encoding on position (multi-frequency) and time
    2. MLP trunk with skip connection at the midpoint
    3. Separate linear output heads for position, scale, rotation, and
       (optionally) opacity deltas
    4. Output heads initialized near zero so the network starts as an identity
       deformation (canonical = deformed at t=0)

The SinusoidalEncoding class is fully implemented and dimension-agnostic — it
works for any input dimensionality (1D time, 2D position, 3D position) and is
reused by other modules (e.g. PINN).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


# ======================================================================
# Positional encoding (fully implemented)
# ======================================================================


class SinusoidalEncoding(nn.Module):
    """Multi-frequency sinusoidal positional encoding.

    For an input vector x in R^D, produces:
        [x, sin(2^0 pi x), cos(2^0 pi x), ..., sin(2^{L-1} pi x), cos(2^{L-1} pi x)]

    This is the NeRF-style encoding that lifts low-dimensional inputs into a
    higher-dimensional space where MLPs can represent high-frequency functions.

    Dimension-agnostic: works for any input dimensionality D.
    Output dim = D * (1 + 2L) where L = num_frequencies.
    """

    def __init__(
        self,
        input_dim: int = 1,
        num_frequencies: int = 10,
        log_sampling: bool = True,
        include_input: bool = True,
    ) -> None:
        """
        Args:
            input_dim: Dimensionality of the input vector.
            num_frequencies: Number of frequency bands L.
            log_sampling: If True, frequencies are 2^{0..L-1} (NeRF-style).
                If False, linearly spaced from 1 to 2^{L-1}.
            include_input: Whether to prepend the raw input to the encoding.
        """
        super().__init__()
        self.input_dim = input_dim
        self.num_frequencies = num_frequencies
        self.include_input = include_input

        if log_sampling:
            freq_bands = 2.0 ** torch.arange(num_frequencies).float()
        else:
            freq_bands = torch.linspace(
                1.0, 2.0 ** (num_frequencies - 1), num_frequencies
            )

        # Scale by pi: sin(2^k * pi * x)
        self.register_buffer("freq_bands", freq_bands * math.pi)  # (L,)

    @property
    def output_dim(self) -> int:
        """Total output dimensionality."""
        d = 2 * self.num_frequencies * self.input_dim  # sin + cos per freq per dim
        if self.include_input:
            d += self.input_dim
        return d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply sinusoidal encoding.

        Args:
            x: (..., D) input tensor where D = input_dim.

        Returns:
            (..., output_dim) encoded tensor.
        """
        # x: (..., D), freq_bands: (L,)
        # Outer product: (..., D, L) -> (..., D*L)
        scaled = x.unsqueeze(-1) * self.freq_bands  # (..., D, L)
        sin_part = torch.sin(scaled)  # (..., D, L)
        cos_part = torch.cos(scaled)  # (..., D, L)

        # Interleave: [sin_f0_d0, cos_f0_d0, sin_f0_d1, cos_f0_d1, ...]
        # Flatten the last two dims
        encoded = torch.cat([sin_part, cos_part], dim=-1)  # (..., D, 2L)
        encoded = encoded.flatten(start_dim=-2)  # (..., D * 2L)

        if self.include_input:
            encoded = torch.cat([x, encoded], dim=-1)  # (..., D + D*2L)

        return encoded


# ======================================================================
# Deformation MLP (fully implemented)
# ======================================================================


class DeformationMLP(nn.Module):
    """MLP that predicts per-Gaussian deformations conditioned on time.

    Input:  concatenation of encoded position and encoded time
    Output: separate heads for delta_means, delta_scales, delta_rotations,
            delta_opacity

    The architecture uses a skip connection at the midpoint layer (following
    the NeRF convention) to help gradients flow through deep networks.

    Output heads are initialized with very small weights (std=1e-4) so that
    the deformation starts near identity — at t=0 the deformed Gaussians
    are nearly identical to the canonical ones.

    Args at construction:
        spatial_dim: 2 or 3. Controls position encoding input dim and output
            head sizes (delta_means has spatial_dim outputs, delta_scales has
            spatial_dim outputs).
        hidden_dim: Width of hidden layers.
        num_layers: Total number of hidden layers (skip at num_layers // 2).
        pos_freq: Number of positional encoding frequencies for position.
        time_freq: Number of positional encoding frequencies for time.
        predict_opacity: Whether to predict opacity deltas.
    """

    def __init__(
        self,
        spatial_dim: int = 3,
        hidden_dim: int = 256,
        num_layers: int = 6,
        pos_freq: int = 6,
        time_freq: int = 10,
        predict_opacity: bool = False,
    ) -> None:
        super().__init__()
        self.spatial_dim = spatial_dim
        self.predict_opacity = predict_opacity

        # Positional encodings
        self.pos_encoding = SinusoidalEncoding(
            input_dim=spatial_dim, num_frequencies=pos_freq
        )
        self.time_encoding = SinusoidalEncoding(
            input_dim=1, num_frequencies=time_freq
        )

        input_dim = self.pos_encoding.output_dim + self.time_encoding.output_dim
        skip_layer = num_layers // 2

        # Build trunk layers
        layers_before_skip: list[nn.Module] = []
        layers_after_skip: list[nn.Module] = []

        # First layer
        layers_before_skip.append(nn.Linear(input_dim, hidden_dim))
        layers_before_skip.append(nn.ReLU(inplace=True))

        for i in range(1, num_layers):
            if i == skip_layer:
                # Skip connection: concatenate input features again
                layers_after_skip.append(
                    nn.Linear(hidden_dim + input_dim, hidden_dim)
                )
                layers_after_skip.append(nn.ReLU(inplace=True))
            elif i < skip_layer:
                layers_before_skip.append(nn.Linear(hidden_dim, hidden_dim))
                layers_before_skip.append(nn.ReLU(inplace=True))
            else:
                layers_after_skip.append(nn.Linear(hidden_dim, hidden_dim))
                layers_after_skip.append(nn.ReLU(inplace=True))

        self.trunk_before_skip = nn.Sequential(*layers_before_skip)
        self.trunk_after_skip = nn.Sequential(*layers_after_skip)
        self._input_dim = input_dim

        # Output heads — separate linear layers, small init
        D = spatial_dim
        self.head_means = nn.Linear(hidden_dim, D)
        self.head_scales = nn.Linear(hidden_dim, D)
        self.head_rotations = nn.Linear(hidden_dim, 4)  # always 4D quaternion

        self.head_opacity: nn.Linear | None = None
        if predict_opacity:
            self.head_opacity = nn.Linear(hidden_dim, 1)

        # Initialize output heads near zero for identity deformation
        for head in [self.head_means, self.head_scales, self.head_rotations]:
            nn.init.normal_(head.weight, std=1e-4)
            nn.init.zeros_(head.bias)
        if self.head_opacity is not None:
            nn.init.normal_(self.head_opacity.weight, std=1e-4)
            nn.init.zeros_(self.head_opacity.bias)

    def forward(
        self,
        positions: torch.Tensor,
        time: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Predict deformation deltas for each Gaussian at time t.

        Args:
            positions: (N, D) canonical Gaussian centers, D = spatial_dim.
            time: Scalar, (1,), or (N, 1) time values. Scalars and (1,) are
                broadcast to all N Gaussians.

        Returns:
            Dict with:
                'delta_means':     (N, D)
                'delta_scales':    (N, D)
                'delta_rotations': (N, 4)
                'delta_opacity':   (N, 1)  — only if predict_opacity=True
        """
        N = positions.shape[0]

        # Encode position: (N, D) -> (N, pos_enc_dim)
        pos_enc = self.pos_encoding(positions)

        # Encode time: ensure (N, 1) then encode -> (N, time_enc_dim)
        if time.dim() == 0:
            time = time.unsqueeze(0)
        if time.shape[0] == 1:
            time = time.expand(N, -1) if time.dim() == 2 else time.unsqueeze(-1).expand(N, 1)
        elif time.dim() == 1:
            time = time.unsqueeze(-1)
        time_enc = self.time_encoding(time)

        # Concatenate and pass through trunk
        x = torch.cat([pos_enc, time_enc], dim=-1)  # (N, input_dim)
        h = self.trunk_before_skip(x)                # (N, hidden_dim)
        h = torch.cat([h, x], dim=-1)                # skip connection
        h = self.trunk_after_skip(h)                  # (N, hidden_dim)

        result = {
            "delta_means": self.head_means(h),
            "delta_scales": self.head_scales(h),
            "delta_rotations": self.head_rotations(h),
        }
        if self.head_opacity is not None:
            result["delta_opacity"] = self.head_opacity(h).squeeze(-1)

        return result
