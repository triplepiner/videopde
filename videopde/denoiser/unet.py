"""Physics-informed U-Net for velocity field denoising.

Architecture: encoder-decoder with skip connections, operating on
velocity fields (spatial_dim channels). Dimension-agnostic via
config.data.spatial_dim (uses Conv2d for 2D, Conv3d for 3D).

The network takes noisy velocity fields and produces denoised outputs
that better satisfy physical constraints (e.g., divergence-free for
incompressible flow).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from videopde.config import DenoiserConfig, DataConfig


class ConvBlock(nn.Module):
    """Double convolution block: Conv -> BN -> ReLU -> Conv -> BN -> ReLU.

    Dimension-agnostic: uses Conv2d or Conv3d based on spatial_dim.
    """

    def __init__(self, in_channels: int, out_channels: int, spatial_dim: int = 2) -> None:
        super().__init__()
        self.spatial_dim = spatial_dim

        # TODO: Build double conv block:
        #   Conv = nn.Conv2d if spatial_dim == 2 else nn.Conv3d
        #   BN = nn.BatchNorm2d if spatial_dim == 2 else nn.BatchNorm3d
        #   self.block = nn.Sequential(
        #       Conv(in_channels, out_channels, 3, padding=1),
        #       BN(out_channels),
        #       nn.ReLU(inplace=True),
        #       Conv(out_channels, out_channels, 3, padding=1),
        #       BN(out_channels),
        #       nn.ReLU(inplace=True),
        #   )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through double convolution.

        Args:
            x: (B, C_in, *spatial) input tensor.

        Returns:
            (B, C_out, *spatial) output tensor.
        """
        # TODO: return self.block(x)
        raise NotImplementedError


class PhysicsUNet(nn.Module):
    """U-Net for velocity field denoising.

    Encoder: ConvBlock -> MaxPool, repeated num_levels times.
    Bottleneck: ConvBlock at the coarsest resolution.
    Decoder: Upsample -> Concat(skip) -> ConvBlock, repeated num_levels times.

    Input channels = output channels = spatial_dim (velocity components).
    """

    def __init__(self, data_config: DataConfig, denoiser_config: DenoiserConfig) -> None:
        super().__init__()
        self.spatial_dim = data_config.spatial_dim
        self.num_levels = denoiser_config.num_levels
        self.base_channels = denoiser_config.base_channels

        # TODO: Build U-Net architecture:
        #   Pool = nn.MaxPool2d(2) or nn.MaxPool3d(2)
        #   Up = nn.Upsample(scale_factor=2, mode='bilinear'/'trilinear')
        #
        #   Encoder:
        #   level 0: ConvBlock(spatial_dim, base_channels)
        #   level i: ConvBlock(base_channels * 2^(i-1), base_channels * 2^i)
        #
        #   Bottleneck: ConvBlock(base_channels * 2^(L-1), base_channels * 2^L)
        #
        #   Decoder (mirror of encoder with skip connections):
        #   level i: ConvBlock(base_channels * 2^(i+1), base_channels * 2^i)
        #            (input has 2x channels due to skip concatenation)
        #
        #   Output: Conv 1x1 -> spatial_dim channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Denoise a velocity field.

        Args:
            x: (B, spatial_dim, *grid_resolution) noisy velocity field.

        Returns:
            (B, spatial_dim, *grid_resolution) denoised velocity field.
        """
        # TODO: Implement U-Net forward:
        #   1. Encoder path: store skip connections at each level
        #   2. Bottleneck
        #   3. Decoder path: upsample + concat skip + conv block
        #   4. Output 1x1 conv
        raise NotImplementedError
