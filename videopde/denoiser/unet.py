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


# ======================================================================
# 3D+T architectures
# ======================================================================


class TemporalBlock(nn.Module):
    """1D temporal convolution with residual connection.

    Applies Conv1d along the time dimension at each spatial location
    independently, mixing temporal features while preserving spatial structure.
    """

    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=padding),
            nn.GroupNorm(min(8, channels), channels),
            nn.SiLU(inplace=True),
            nn.Conv1d(channels, channels, kernel_size, padding=padding),
            nn.GroupNorm(min(8, channels), channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, C, T) → (N, C, T) with residual."""
        return x + self.block(x)


class SpatioTemporalDenoiser3D(nn.Module):
    """Factored spatial-then-temporal denoiser for 3D+T velocity fields.

    Since PyTorch has no Conv4d, this factored architecture handles
    (B, 3, Nx, Ny, Nz, T) inputs by:
        1. Reshaping to (B*T, 3, Nx, Ny, Nz) — per-timestep spatial processing
        2. Applying a 3D U-Net (Conv3d on x, y, z)
        3. Reshaping back and applying temporal Conv1d at each spatial point
        4. Projecting back to 3 velocity channels

    Inspired by factored video architectures (SlowFast, TimeSformer).

    Args:
        in_channels: Number of velocity components (3 for 3D flow).
        base_channels: Starting channel count for U-Net, doubled each level.
        num_levels: Number of encoder/decoder levels.
        temporal_kernel: Kernel size for temporal Conv1d block.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 16,
        num_levels: int = 3,
        temporal_kernel: int = 3,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels

        channels = [base_channels * (2**i) for i in range(num_levels)]
        bottleneck_ch = channels[-1] * 2
        self.mid_channels = channels[0]

        # --- Spatial 3D U-Net (processes x, y, z per timestep) ---
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        prev_ch = in_channels
        for ch in channels:
            self.encoders.append(ConvBlock(prev_ch, ch))
            self.pools.append(nn.MaxPool3d(2))
            prev_ch = ch

        self.bottleneck = ConvBlock(prev_ch, bottleneck_ch)

        self.upsamples = nn.ModuleList()
        self.decoders = nn.ModuleList()
        prev_ch = bottleneck_ch
        for ch in reversed(channels):
            self.upsamples.append(
                nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False)
            )
            self.decoders.append(ConvBlock(prev_ch + ch, ch))
            prev_ch = ch

        # --- Temporal mixing block ---
        self.temporal_block = TemporalBlock(self.mid_channels, temporal_kernel)

        # --- Final projection (per-timestep) ---
        self.final_conv = nn.Conv3d(self.mid_channels, in_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Denoise a 3D+T velocity field.

        Args:
            x: (B, 3, Nx, Ny, Nz, T) noisy velocity field.

        Returns:
            (B, 3, Nx, Ny, Nz, T) denoised velocity field.
        """
        B, C, Nx, Ny, Nz, T = x.shape

        # --- Step 1: Spatial U-Net on each timestep ---
        # (B, C, Nx, Ny, Nz, T) → (B*T, C, Nx, Ny, Nz)
        h = x.permute(0, 5, 1, 2, 3, 4).reshape(B * T, C, Nx, Ny, Nz)

        skips = []
        for enc, pool in zip(self.encoders, self.pools):
            h = enc(h)
            skips.append(h)
            h = pool(h)

        h = self.bottleneck(h)

        for up, dec, skip in zip(self.upsamples, self.decoders, reversed(skips)):
            h = up(h)
            if h.shape[2:] != skip.shape[2:]:
                pad = []
                for i in range(2, h.ndim):
                    diff = skip.size(i) - h.size(i)
                    pad = [0, diff] + pad
                h = F.pad(h, pad)
            h = torch.cat([h, skip], dim=1)
            h = dec(h)

        # h: (B*T, mid_channels, Nx, Ny, Nz)
        mid_ch = h.shape[1]

        # --- Step 2: Temporal mixing ---
        # Reshape: (B*T, mid_ch, Nx, Ny, Nz) → (B, T, mid_ch, Nx, Ny, Nz)
        h = h.reshape(B, T, mid_ch, Nx, Ny, Nz)
        # → (B, Nx, Ny, Nz, mid_ch, T) for per-voxel temporal conv
        h = h.permute(0, 3, 4, 5, 2, 1).contiguous()
        S = Nx * Ny * Nz
        h = h.reshape(B * S, mid_ch, T)

        h = self.temporal_block(h)  # (B*S, mid_ch, T)

        # --- Step 3: Project back ---
        # (B*S, mid_ch, T) → (B, Nx, Ny, Nz, mid_ch, T)
        h = h.reshape(B, Nx, Ny, Nz, mid_ch, T)
        # → (B, T, mid_ch, Nx, Ny, Nz) → (B*T, mid_ch, Nx, Ny, Nz)
        h = h.permute(0, 5, 4, 1, 2, 3).contiguous().reshape(B * T, mid_ch, Nx, Ny, Nz)

        h = self.final_conv(h)  # (B*T, in_channels, Nx, Ny, Nz)

        # → (B, T, C, Nx, Ny, Nz) → (B, C, Nx, Ny, Nz, T)
        return h.reshape(B, T, C, Nx, Ny, Nz).permute(0, 2, 3, 4, 5, 1).contiguous()


class SliceDenoiser3D(nn.Module):
    """Multi-axis slice denoiser for 3D+T velocity fields.

    Processes the 3D volume by applying the existing 2D+T PhysicsDenoiserUNet
    on 2D slices along each spatial axis (x, y, z), then averaging the
    three predictions. Simpler and slower than SpatioTemporalDenoiser3D,
    but requires no new architecture code beyond the existing 2D+T U-Net.

    Args:
        in_channels: Number of velocity components (3 for 3D flow).
        base_channels: Starting channel count for inner U-Net.
        num_levels: Number of encoder/decoder levels.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 16,
        num_levels: int = 3,
    ) -> None:
        super().__init__()
        self.unet_2d = PhysicsDenoiserUNet(
            in_channels=in_channels,
            base_channels=base_channels,
            num_levels=num_levels,
        )

    def _process_axis(self, x: torch.Tensor, axis: int) -> torch.Tensor:
        """Slice along one spatial axis, process with 2D+T U-Net, reassemble.

        Args:
            x: (B, C, Nx, Ny, Nz, T) input volume.
            axis: Spatial axis to slice along (0=x, 1=y, 2=z),
                  corresponding to tensor dims 2, 3, 4.

        Returns:
            (B, C, Nx, Ny, Nz, T) predictions from this axis.
        """
        B, C, Nx, Ny, Nz, T = x.shape
        dim = axis + 2  # tensor dimension for this spatial axis
        N_slice = x.shape[dim]

        # Move slice axis right after batch: (B, C, ..., T) → (B, N_slice, C, H, W, T)
        perm_fwd = list(range(6))
        perm_fwd.remove(dim)
        perm_fwd.insert(1, dim)
        h = x.permute(*perm_fwd)  # (B, N_slice, C, H, W, T)

        # Merge slice dim into batch: (B*N_slice, C, H, W, T)
        inner_shape = h.shape[2:]  # (C, H, W, T)
        h = h.reshape(B * N_slice, *inner_shape)

        # Process with 2D+T U-Net
        h = self.unet_2d(h)

        # Restore: (B, N_slice, C, H, W, T)
        h = h.reshape(B, N_slice, *inner_shape)

        # Invert the permutation
        perm_inv = [0] * 6
        for i, p in enumerate(perm_fwd):
            perm_inv[p] = i
        return h.permute(*perm_inv).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Denoise by averaging predictions from x-, y-, and z-axis slices.

        Args:
            x: (B, 3, Nx, Ny, Nz, T) noisy velocity field.

        Returns:
            (B, 3, Nx, Ny, Nz, T) denoised velocity field.
        """
        out = self._process_axis(x, 0)
        out = out + self._process_axis(x, 1)
        out = out + self._process_axis(x, 2)
        return out / 3.0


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
