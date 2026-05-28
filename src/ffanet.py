"""
FFA-Net: Feature Fusion Attention Network for Single Image Dehazing.

Reference: Qin et al., "FFA-Net: Feature Fusion Attention Network for
Single Image Dehazing", AAAI 2020.

This implementation includes the core components needed for cross-domain
transfer in D2D-Astro:
  - Feature Attention (FA): channel attention + spatial attention
  - Basic Block: local residual + FA
  - Group Architecture: multiple basic blocks with skip connections

Pre-trained weights on RESIDE dataset should be downloaded separately.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """Squeeze-and-excitation style channel attention."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        w = self.gap(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w


class SpatialAttention(nn.Module):
    """Pixel-level attention via two conv layers."""

    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels // 8, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 8, 1, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.conv(x)


class FeatureAttention(nn.Module):
    """
    FA block: channel attention → spatial attention.
    Both operate on the same input, then sum with input residual.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.ca = ChannelAttention(channels)
        self.sa = SpatialAttention(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.sa(self.ca(x))


class BasicBlock(nn.Module):
    """FFA-Net basic block: two conv layers + Feature Attention + local residual."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.fa = FeatureAttention(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        out = self.fa(out)
        return out + residual


class GroupBlock(nn.Module):
    """A group of N basic blocks with a final skip connection."""

    def __init__(self, channels: int, num_blocks: int = 3):
        super().__init__()
        self.blocks = nn.Sequential(*[BasicBlock(channels) for _ in range(num_blocks)])
        self.tail = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.blocks(x)
        out = self.tail(out)
        return out + residual


class FFAnet(nn.Module):
    """
    FFA-Net for single image dehazing.

    Used as the first stage in D2D-Astro: takes in a noisy R-band star image
    and produces an intermediate image with baseline (diffuse) noise removed.

    Architecture: shallow conv → 3 group blocks → conv → output + global skip

    Args:
        in_channels: input channels (1 for monochrome, 3 for RESIDE)
        mid_channels: internal feature channels
        num_groups: number of GroupBlocks
        blocks_per_group: BasicBlocks per group
    """

    def __init__(self, in_channels: int = 1, mid_channels: int = 64,
                 num_groups: int = 3, blocks_per_group: int = 3):
        super().__init__()
        self.shallow = nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1)

        self.groups = nn.ModuleList([
            GroupBlock(mid_channels, blocks_per_group)
            for _ in range(num_groups)
        ])

        self.tail = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, in_channels, kernel_size=3, padding=1),
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shallow = self.relu(self.shallow(x))
        features = shallow
        for group in self.groups:
            features = group(features)
        out = self.tail(features)
        return out + x


def _count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = FFAnet(in_channels=1, mid_channels=64)
    print(f"FFAnet parameters: {_count_parameters(model):,}")

    dummy = torch.randn(2, 1, 640, 480)
    out = model(dummy)
    print(f"Input:  {dummy.shape}")
    print(f"Output: {out.shape}")
