"""
Astronomical Multi-scale Feature Fusion (AMFF) module.

Core innovation of AMDnet: replaces standard convolutions in U-Net with
4 parallel pathways that each specialize in different spatial scales of
astronomical targets — from single-pixel faint stars to large extended sources.

Pathways:
  FP  (Fine-grained)   : 1x1 conv — pixel-level sensitivity for isolated faint stars
  CP  (Core)           : 3x3 conv — backbone for mid-scale spatial features
  CGP (Coarse-grained) : 5x5 conv — large bright stars and residual clumps
  BP  (Boundary)       : upsample→conv→pool — sharpens star boundaries, reduces
                           blur from small-target pixel insufficiency

MFM (Multi-scale Fusion Mechanism):
  1. Concat all pathways → 1x1 conv (adaptive learned weighting)
  2. Element-wise sum across pathways (reinforce common features)
  3. Concat fused + sum → final 1x1 refinement → output
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BoundaryPathway(nn.Module):
    """
    BP: upsample → conv → maxpool dynamic dilation structure.

    Designed to mitigate the blurring of small-target boundaries caused
    by insufficient pixel support. The up-down sampling creates an
    effective dilated receptive field without the grid artifacts of
    standard dilated convolutions.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        mid_channels = max(out_channels // 2, 8)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(mid_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.proj = nn.Conv2d(mid_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity_h, identity_w = x.shape[2], x.shape[3]
        x = self.upsample(x)
        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x)
        x = self.pool(x)
        x = F.interpolate(x, size=(identity_h, identity_w),
                          mode="bilinear", align_corners=False)
        x = self.proj(x)
        return x


class AMFF(nn.Module):
    """
    Astronomical Multi-scale Feature Fusion module.

    Replaces a standard convolutional layer in encoder-decoder architectures.
    Four parallel pathways with distinct receptive fields ensure simultaneous
    sensitivity to targets spanning orders of magnitude in spatial scale.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        # Each pathway outputs out_channels so the sum/concat dimensions match
        self.fp = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
        )

        self.cp = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
        )

        self.cgp = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=5, padding=2),
            nn.BatchNorm2d(out_channels),
        )

        self.bp = BoundaryPathway(in_channels, out_channels)

        # MFM: Multi-scale Fusion Mechanism
        self.fuse_conv = nn.Conv2d(out_channels * 4, out_channels, kernel_size=1)
        self.fuse_bn = nn.BatchNorm2d(out_channels)
        self.refine_conv = nn.Conv2d(out_channels * 2, out_channels, kernel_size=1)
        self.refine_bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f1 = F.relu(self.fp(x))   # fine-grained
        f2 = F.relu(self.cp(x))   # core
        f3 = F.relu(self.cgp(x))  # coarse-grained
        f4 = F.relu(self.bp(x))   # boundary

        # Adaptive weighted fusion via 1x1 conv over concatenated features
        concat = torch.cat([f1, f2, f3, f4], dim=1)
        f_fusion = F.relu(self.fuse_bn(self.fuse_conv(concat)))

        # Complementary: element-wise sum reinforces common features
        f_sum = f1 + f2 + f3 + f4

        # Final refinement: concat adaptive fusion with sum, then 1x1
        combined = torch.cat([f_fusion, f_sum], dim=1)
        out = F.relu(self.refine_bn(self.refine_conv(combined)))
        return out


class DownBlock(nn.Module):
    """Encoder block: AMFF → MaxPool for progressive downsampling."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.amff = AMFF(in_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.amff(x)
        down = self.pool(features)
        return down, features


class UpBlock(nn.Module):
    """Decoder block: TransposedConv → AMFF with skip connection."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.up_conv = nn.ConvTranspose2d(in_channels, out_channels,
                                          kernel_size=2, stride=2)
        self.amff = AMFF(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up_conv(x)
        x = torch.cat([x, skip], dim=1)
        x = self.amff(x)
        return x
