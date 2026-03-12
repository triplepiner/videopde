"""Physics-informed U-Net and baseline denoiser for velocity fields.

Architecture uses Conv3d throughout — the three "spatial" dimensions for
2D+T are (x, y, time). Input tensor layout: (B, C, Nx, Ny, T) where
C = spatial_dim (2 for 2D flow, 3 for 3D flow).

NOTE on 3D+T extension: For 3D spatial data, the input would be
(B, 3, Nx, Ny, Nz, T) — a 4D volume requiring Conv4d, which does not
exist in PyTorch. Extending to 3D+T will require architectural changes:
factored (3D spatial + 1D temporal) convolutions, treating one dimension
as batch, or a custom Conv4d implementation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Double convolution: Conv3d → GroupNorm(8) → SiLU → Conv3d → GroupNorm(8) → SiLU."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class PhysicsDenoiserUNet(nn.Module):
    """3D U-Net for velocity field denoising.

    3 encoder levels + bottleneck + 3 decoder levels with skip connections.
    Channel progression (default base_channels=16, num_levels=3):
        [in] -> [16] -> [32] -> [64] -> [128 bottleneck] -> [64] -> [32] -> [16] -> [out]

    Args:
        in_channels: Number of input/output channels (= spatial_dim, typically 2).
        base_channels: Starting channel count, doubled at each level.
        num_levels: Number of encoder/decoder levels.
    """

    def __init__(
        self,
        in_channels: int = 2,
        base_channels: int = 16,
        num_levels: int = 3,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels

        # Channel list: [16, 32, 64] for default config
        channels = [base_channels * (2**i) for i in range(num_levels)]
        bottleneck_ch = channels[-1] * 2  # 128

        # Encoder path
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        prev_ch = in_channels
        for ch in channels:
            self.encoders.append(ConvBlock(prev_ch, ch))
            self.pools.append(nn.MaxPool3d(2))
            prev_ch = ch

        # Bottleneck
        self.bottleneck = ConvBlock(prev_ch, bottleneck_ch)

        # Decoder path
        self.upsamples = nn.ModuleList()
        self.decoders = nn.ModuleList()
        prev_ch = bottleneck_ch
        for ch in reversed(channels):
            self.upsamples.append(
                nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False)
            )
            # After concat with skip, input channels = prev_ch + ch
            self.decoders.append(ConvBlock(prev_ch + ch, ch))
            prev_ch = ch

        # Final 1x1 conv to map back to velocity channels
        self.final_conv = nn.Conv3d(channels[0], in_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Denoise a velocity field.

        Args:
            x: (B, in_channels, Nx, Ny, T) noisy velocity field.

        Returns:
            (B, in_channels, Nx, Ny, T) denoised velocity field.
        """
        # Encoder: store skip connections
        skips = []
        for enc, pool in zip(self.encoders, self.pools):
            x = enc(x)
            skips.append(x)
            x = pool(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder: upsample + pad to match skip + concat + conv
        for up, dec, skip in zip(self.upsamples, self.decoders, reversed(skips)):
            x = up(x)
            # Pad if spatial dims don't match (happens with odd input sizes)
            if x.shape[2:] != skip.shape[2:]:
                pad = []
                for i in range(2, x.ndim):
                    diff = skip.size(i) - x.size(i)
                    pad = [0, diff] + pad
                x = F.pad(x, pad)
            x = torch.cat([x, skip], dim=1)
            x = dec(x)

        return self.final_conv(x)


class SimpleConvDenoiser(nn.Module):
    """Baseline denoiser: 5 residual Conv3d layers, no U-Net structure.

    Same input/output interface as PhysicsDenoiserUNet. This is the
    "generic learned denoiser" baseline for ablation studies — it lacks
    the multi-scale structure that helps preserve large-scale flow features.

    Args:
        in_channels: Number of input/output channels (= spatial_dim).
        hidden_channels: Width of hidden layers.
    """

    def __init__(self, in_channels: int = 2, hidden_channels: int = 32) -> None:
        super().__init__()
        self.input_conv = nn.Sequential(
            nn.Conv3d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_channels),
            nn.SiLU(inplace=True),
        )
        self.res_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv3d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
                    nn.GroupNorm(8, hidden_channels),
                    nn.SiLU(inplace=True),
                )
                for _ in range(5)
            ]
        )
        self.output_conv = nn.Conv3d(hidden_channels, in_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Denoise a velocity field.

        Args:
            x: (B, in_channels, *spatial, T) noisy velocity field.

        Returns:
            Same shape, denoised.
        """
        h = self.input_conv(x)
        for block in self.res_blocks:
            h = h + block(h)
        return self.output_conv(h)


def count_parameters(model: nn.Module, verbose: bool = False) -> int:
    """Count total (and optionally per-layer) trainable parameters.

    Args:
        model: Any nn.Module.
        verbose: If True, print per-parameter counts.

    Returns:
        Total number of trainable parameters.
    """
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if verbose:
        for name, p in model.named_parameters():
            if p.requires_grad:
                print(f"  {name:60s} {p.numel():>10,d}  {list(p.shape)}")
        print(f"  {'TOTAL':60s} {total:>10,d}")
    return total
