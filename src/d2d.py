"""
D2D-Astro: Dehazing-to-Denoising two-stage framework for astronomical images.

Stage 1 (FFAnet): Cross-domain knowledge transfer — uses a pre-trained
    dehazing model to remove diffuse baseline noise (fluctuating background,
    system noise) without any target-domain labels.

Stage 2 (AMDnet): Refinement — a U-Net with AMFF modules that removes
    local high-brightness noise (cosmic rays, satellite trails) and residual
    artifacts from Stage 1, while preserving faint star boundaries.

Training follows a cascaded transfer strategy:
  1. Pre-train FFAnet on RESIDE (or load pre-trained weights)
  2. Freeze FFAnet, train AMDnet on the few-shot astronomical dataset
     using weighted L1 loss to protect faint star pixels.
"""

import torch
import torch.nn as nn

try:
    from .ffanet import FFAnet
    from .amdnet import AMDnet
except ImportError:
    from ffanet import FFAnet
    from amdnet import AMDnet


class WeightedL1Loss(nn.Module):
    """
    Weighted L1 loss that emphasizes foreground star pixels.

    Stars occupy very few pixels in an astronomical image. Without weighting,
    the model would optimize for the abundant background pixels and sacrifice
    faint star recovery. Higher weights on star pixels force the optimizer
    to focus on accurate photometric and boundary preservation.

    The weight map is constructed from the ground-truth star image:
      w_i = 1 + alpha * (star_signal_i / max(star_signal))
    where alpha controls the relative importance of star vs background pixels.
    """

    def __init__(self, alpha: float = 10.0, star_threshold: float = 0.05):
        """
        Args:
            alpha: weight multiplier for star pixels (default 10x)
            star_threshold: pixels above this fraction of max value get boosted
        """
        super().__init__()
        self.alpha = alpha
        self.star_threshold = star_threshold

    def _compute_weight_map(self, gt: torch.Tensor) -> torch.Tensor:
        """Build per-pixel weight map from ground truth star image."""
        b, c, h, w = gt.shape
        gt_flat = gt.reshape(b, c, -1)
        max_vals = gt_flat.max(dim=-1, keepdim=True)[0].view(b, c, 1, 1).clamp(min=1e-8)
        normalized = gt / max_vals
        # Star pixels get weight (1 + alpha), background stays ~1
        weights = 1.0 + self.alpha * (normalized > self.star_threshold).float()
        return weights

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        weights = self._compute_weight_map(target)
        abs_error = torch.abs(pred - target)
        return (weights * abs_error).mean()


class D2D(nn.Module):
    """
    D2D-Astro: Dehazing-to-Denoising two-stage framework.

    Stage 1 (FFAnet): removes diffuse baseline noise
    Stage 2 (AMDnet): refines — removes local high-brightness noise + residuals

    Usage:
        # Stage 1: baseline noise removal (no gradients needed if frozen)
        intermediate = d2d.stage1(noisy_image)

        # Stage 2: refinement (this is what gets trained)
        residual = d2d.stage2(intermediate)
        clean = intermediate - residual

        # Or all at once:
        clean = d2d(noisy_image)
    """

    def __init__(self, ffanet_channels: int = 64,
                 amdnet_base_channels: int = 32,
                 freeze_stage1: bool = True):
        super().__init__()
        self.stage1 = FFAnet(in_channels=1, mid_channels=ffanet_channels)
        self.stage2 = AMDnet(in_channels=1, base_channels=amdnet_base_channels)

        if freeze_stage1:
            for param in self.stage1.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full D2D pipeline.

        Args:
            x: noisy R-band star image [B, 1, H, W]

        Returns:
            denoised image [B, 1, H, W]
        """
        intermediate = self.stage1(x)
        noise_residual = self.stage2(intermediate)
        return intermediate - noise_residual

    def forward_stage1(self, x: torch.Tensor) -> torch.Tensor:
        """Stage 1 only: cross-domain baseline noise removal."""
        return self.stage1(x)

    def forward_stage2(self, intermediate: torch.Tensor) -> torch.Tensor:
        """Stage 2 only: refine → subtract residual → clean image."""
        noise_residual = self.stage2(intermediate)
        return intermediate - noise_residual

    def get_trainable_parameters(self):
        """Return trainable params — typically only stage2 for few-shot setting."""
        return filter(lambda p: p.requires_grad, self.parameters())


def _count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    d2d = D2D(freeze_stage1=True)
    print(f"D2D trainable params: {sum(p.numel() for p in d2d.parameters() if p.requires_grad):,}")

    dummy = torch.randn(2, 1, 640, 480)
    clean = d2d(dummy)
    print(f"Input:  {dummy.shape}")
    print(f"Output: {clean.shape}")
