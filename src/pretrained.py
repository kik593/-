"""
Download or initialize pretrained FFAnet weights for cross-domain transfer.

The D2D framework requires a pretrained dehazing model for Stage 1. This script:
  1. Attempts to download official FFA-Net weights trained on RESIDE
  2. Falls back to creating a randomized initialization (for development/testing)
  3. For production use: train FFAnet on RESIDE-OTS first, then load here

FFA-Net reference: https://github.com/zhilin007/FFA-Net
RESIDE dataset: https://sites.google.com/view/reside-dehaze-datasets
"""

import hashlib
import os
import urllib.request
from pathlib import Path

import torch

try:
    from .ffanet import FFAnet
except ImportError:
    from ffanet import FFAnet

# Known-good FFA-Net pretrained URL (official GitHub release)
FFANET_URL = (
    "https://github.com/zhilin007/FFA-Net/releases/download/v1.0/"
    "net_ffa_indoor.pth"  # Indoor RESIDE model — closest to astronomical baseline
)
# Fallback: try OTS (Outdoor Training Set) model
FFANET_URL_FALLBACK = (
    "https://github.com/zhilin007/FFA-Net/releases/download/v1.0/"
    "net_ffa_ots.pth"
)

CACHE_DIR = Path.home() / ".cache" / "d2d_astro"


def _download_url(url: str, dest: Path) -> bool:
    """Download file with progress indication."""
    try:
        print(f"  Downloading: {url}")
        urllib.request.urlretrieve(url, dest)
        return True
    except Exception as e:
        print(f"  Download failed: {e}")
        return False


def get_ffanet_pretrained(in_channels: int = 1,
                          mid_channels: int = 64,
                          cache_dir: Path = None) -> dict:
    """
    Load pretrained FFAnet weights for D2D Stage 1.

    Priority:
      1. Local checkpoint at checkpoints/ffanet_pretrained.pth
      2. Download from GitHub releases (3-channel RESIDE model)
      3. Random initialization (development fallback)

    Args:
        in_channels: 1 for monochrome R-band, 3 for RGB
        mid_channels: feature dimension
        cache_dir: cache directory for downloaded weights

    Returns:
        state_dict for FFAnet (may need channel adaptation for 1→3 or 3→1)
    """
    cache_dir = cache_dir or CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Check local first
    local_path = Path("checkpoints/ffanet_pretrained.pth")
    if local_path.exists():
        print(f"Loading pretrained FFAnet from {local_path}")
        return torch.load(local_path, map_location="cpu", weights_only=True)

    # Try download
    for url in [FFANET_URL, FFANET_URL_FALLBACK]:
        dest = cache_dir / Path(url).name
        if dest.exists():
            print(f"Loading cached FFAnet from {dest}")
            try:
                return torch.load(dest, map_location="cpu", weights_only=True)
            except Exception:
                pass  # Corrupted, re-download

        if _download_url(url, dest):
            try:
                state = torch.load(dest, map_location="cpu", weights_only=True)
                print(f"Successfully loaded pretrained FFAnet")
                return state
            except Exception as e:
                print(f"Failed to load weights: {e}")

    # Fallback: random init
    print("No pretrained weights found. Using random initialization.")
    print("For best results, train FFAnet on RESIDE first:")
    print("  python pretrain_ffanet.py --dataset RESIDE-OTS --epochs 200")
    model = FFAnet(in_channels=in_channels, mid_channels=mid_channels)
    return model.state_dict()


def load_ffanet_with_adaptation(ffanet: FFAnet, state_dict: dict) -> FFAnet:
    """
    Load weights with channel adaptation for 3→1 or 1→3.

    RESIDE models are typically 3-channel RGB. R-band astronomical images
    are 1-channel monochrome. We average the RGB weights from the first conv
    layer (or replicate for 1→3).
    """
    model_state = ffanet.state_dict()

    # Check if channel mismatch in shallow conv
    if "shallow.weight" in state_dict:
        src_ch = state_dict["shallow.weight"].shape[1]
        tgt_ch = model_state["shallow.weight"].shape[1]

        if src_ch != tgt_ch and src_ch == 3 and tgt_ch == 1:
            # 3→1: average RGB channels
            print(f"Adapting pretrained weights: {src_ch}-channel → {tgt_ch}-channel")
            state_dict["shallow.weight"] = state_dict["shallow.weight"].mean(dim=1, keepdim=True)
        elif src_ch != tgt_ch and src_ch == 1 and tgt_ch == 3:
            # 1→3: replicate
            state_dict["shallow.weight"] = state_dict["shallow.weight"].repeat(1, 3, 1, 1)

    # Also adapt tail conv (last layer)
    if "tail.2.weight" in state_dict:
        src_ch = state_dict["tail.2.weight"].shape[0]
        tgt_ch = model_state["tail.2.weight"].shape[0]
        if src_ch != tgt_ch and src_ch == 3 and tgt_ch == 1:
            state_dict["tail.2.weight"] = state_dict["tail.2.weight"].mean(dim=0, keepdim=True)
            if "tail.2.bias" in state_dict:
                state_dict["tail.2.bias"] = state_dict["tail.2.bias"].mean(dim=0, keepdim=True)
        elif src_ch != tgt_ch and src_ch == 1 and tgt_ch == 3:
            state_dict["tail.2.weight"] = state_dict["tail.2.weight"].repeat(3, 1, 1, 1)
            if "tail.2.bias" in state_dict:
                state_dict["tail.2.bias"] = state_dict["tail.2.bias"].repeat(3)

    # Load with strict=False to handle minor architecture differences
    missing, unexpected = ffanet.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  Missing keys (random init): {len(missing)}")
    if unexpected:
        print(f"  Unexpected keys (ignored): {len(unexpected)}")

    return ffanet


def create_d2d_with_pretrained(in_channels: int = 1,
                               ffanet_channels: int = 64,
                               amdnet_base_channels: int = 32,
                               freeze_stage1: bool = True,
                               device: str = "cpu"):
    """
    Create a D2D instance with pretrained FFAnet weights loaded.

    Returns a ready-to-train D2D instance:
      - stage1 (FFAnet): loaded with pretrained RESIDE weights, frozen
      - stage2 (AMDnet): randomly initialized, trainable
    """
    try:
        from .d2d import D2D
    except ImportError:
        from d2d import D2D

    d2d = D2D(ffanet_channels=ffanet_channels,
              amdnet_base_channels=amdnet_base_channels,
              freeze_stage1=False)  # Unfreeze momentarily to load weights

    state = get_ffanet_pretrained(in_channels=in_channels,
                                  mid_channels=ffanet_channels)
    load_ffanet_with_adaptation(d2d.stage1, state)

    if freeze_stage1:
        for param in d2d.stage1.parameters():
            param.requires_grad = False

    d2d.to(device)
    print(f"D2D ready: stage1 (FFAnet) loaded, stage2 (AMDnet) trainable")
    return d2d


if __name__ == "__main__":
    d2d = create_d2d_with_pretrained()
    dummy = torch.randn(1, 1, 640, 480)
    with torch.no_grad():
        out = d2d(dummy)
    print(f"Test inference: {dummy.shape} → {out.shape}")
