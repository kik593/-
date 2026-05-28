"""
AMDnet: Astronomical Multi-scale Denoising Network.

A U-Net variant where standard convolutions are replaced by AMFF modules.
Designed as the second stage of D2D-Astro, specializing in:
  - Removing local high-brightness noise (cosmic rays, satellite trails)
  - Eliminating residual artifacts from the first stage (FFAnet)
  - Preserving faint star boundaries through multi-scale feature fusion

Operates in residual-learning mode: the network predicts the noise residual
rather than the clean image directly. This is key for few-shot learning
because the residual distribution is sparser and easier to fit.
"""

import torch
import torch.nn as nn

try:
    from .amff import DownBlock, UpBlock
except ImportError:
    from amff import DownBlock, UpBlock


class AMDnet(nn.Module):
    """
    Refinement network for astronomical image denoising.

    Args:
        in_channels: input channels (1 for monochrome R-band)
        base_channels: channels in the first encoder level (default 32)
    """

    def __init__(self, in_channels: int = 1, base_channels: int = 32):
        super().__init__()
        ch = base_channels

        # Encoder: 4 stages of DownBlock (AMFF + MaxPool)
        self.enc1 = DownBlock(in_channels, ch)
        self.enc2 = DownBlock(ch, ch * 2)
        self.enc3 = DownBlock(ch * 2, ch * 4)
        self.enc4 = DownBlock(ch * 4, ch * 8)

        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(ch * 8, ch * 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(ch * 16),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch * 16, ch * 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(ch * 16),
            nn.ReLU(inplace=True),
        )

        # Decoder: 4 stages of UpBlock (TransposedConv → AMFF + skip)
        self.dec4 = UpBlock(ch * 16, ch * 8, ch * 8)
        self.dec3 = UpBlock(ch * 8, ch * 4, ch * 4)
        self.dec2 = UpBlock(ch * 4, ch * 2, ch * 2)
        self.dec1 = UpBlock(ch * 2, ch, ch)

        # Final output: predict noise residual (single channel)
        self.output_conv = nn.Conv2d(ch, in_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        x, skip1 = self.enc1(x)  # ch
        x, skip2 = self.enc2(x)  # ch*2
        x, skip3 = self.enc3(x)  # ch*4
        x, skip4 = self.enc4(x)  # ch*8

        # Bottleneck
        x = self.bottleneck(x)   # ch*16

        # Decoder with skip connections
        x = self.dec4(x, skip4)  # ch*8
        x = self.dec3(x, skip3)  # ch*4
        x = self.dec2(x, skip2)  # ch*2
        x = self.dec1(x, skip1)  # ch

        # Predict noise residual
        noise_residual = self.output_conv(x)
        return noise_residual

    def denoise(self, x: torch.Tensor) -> torch.Tensor:
        """Full denoising: input → output (subtracts predicted residual)."""
        residual = self.forward(x)
        return x - residual


def _count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = AMDnet(in_channels=1, base_channels=32)
    print(f"AMDnet parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    dummy = torch.randn(2, 1, 640, 480)
    residual = model(dummy)
    denoised = model.denoise(dummy)
    print(f"Input:       {dummy.shape}")
    print(f"Residual:    {residual.shape}")
    print(f"Denoised:    {denoised.shape}")
