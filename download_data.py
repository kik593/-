#!/usr/bin/env python3
"""
Download real astronomical R-band star field images for D2D-Astro training.

Primary source: SDSS DR17 SkyServer (reliable HTTP cutout service)
  - Query for star field regions across the sky
  - Download JPEG cutouts → convert to float32 grayscale
  - These serve as high-SNR "clean" reference images
  - Noisy counterparts generated via astronomical degradation model

Output: data/train/ (4 pairs) and data/test/ (96 pairs)
"""

import sys
import time
import argparse
from pathlib import Path
from io import BytesIO

import requests
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from src.data_utils import simulate_observation


SDSS_CUTOUT_URL = (
    "https://skyserver.sdss.org/dr17/SkyServerWS/ImgCutout/getjpeg"
)


def download_sdss_cutout(ra: float, dec: float, size_px: int = 640,
                         band: str = "r") -> np.ndarray | None:
    """
    Download an SDSS R-band image cutout.

    SDSS native resolution is 0.396 arcsec/pixel.
    size_px=640 → ~253 arcsec field of view.

    Args:
        ra, dec: sky coordinates in degrees (J2000)
        size_px: image size in pixels (square)
        band: SDSS band — 'r' for R-band

    Returns:
        float32 [H, W] normalized to [0, 1], or None if failed
    """
    url = (
        f"{SDSS_CUTOUT_URL}"
        f"?ra={ra}&dec={dec}"
        f"&scale=0.396"          # native SDSS pixel scale (arcsec/px)
        f"&width={size_px}"
        f"&height={size_px}"
        f"&opt={band.upper()}"   # R band → grayscale
    )
    try:
        resp = requests.get(url, timeout=30)
        if resp.status_code != 200:
            return None

        img = Image.open(BytesIO(resp.content))
        data = np.array(img, dtype=np.float32)

        # SDSS JPEG returns RGB regardless of opt — convert to grayscale
        if data.ndim == 3 and data.shape[2] == 3:
            # Using luminance weights for R-band emphasis
            data = 0.5 * data[:, :, 0] + 0.3 * data[:, :, 1] + 0.2 * data[:, :, 2]
            data = data / 255.0
        elif data.ndim == 2:
            data = data / 255.0
        else:
            return None

        # Reject blank/error images
        if data.std() < 0.01:
            return None
        # Reject images that are mostly saturated (bright)
        if (data > 0.95).mean() > 0.5:
            return None

        return data.astype(np.float32)

    except Exception:
        return None


# ─── Sky positions ────────────────────────────────────────────────────
# 100 positions covering diverse star densities

SKY_POSITIONS = [
    # Orion (dense star forming) — 10 positions
    (83.82, -5.39), (83.95, -5.50), (83.70, -5.25), (83.60, -5.45),
    (84.10, -5.30), (83.50, -5.15), (84.00, -5.60), (83.75, -5.55),
    (83.88, -5.20), (84.05, -5.35),
    # Pleiades — 5
    (56.75, 24.12), (56.82, 24.18), (56.68, 24.06), (56.90, 24.20),
    (56.60, 24.00),
    # Hyades — 5
    (68.75, 16.50), (68.85, 16.55), (68.65, 16.45), (68.90, 16.60),
    (68.60, 16.40),
    # Galactic center — 10
    (266.42, -29.01), (266.50, -29.05), (266.35, -28.95), (266.55, -29.10),
    (266.30, -28.90), (266.45, -29.08), (266.60, -28.88), (266.25, -29.12),
    (266.48, -28.98), (266.38, -29.15),
    # Cygnus (Milky Way) — 10
    (299.59, 35.20), (299.65, 35.25), (299.55, 35.15), (299.70, 35.30),
    (299.50, 35.10), (299.75, 35.22), (299.45, 35.05), (299.80, 35.35),
    (299.62, 35.18), (299.52, 35.28),
    # Sagittarius — 10
    (270.50, -25.00), (270.60, -25.10), (270.40, -24.90), (270.55, -25.15),
    (270.45, -24.85), (270.65, -25.20), (270.35, -24.80), (270.58, -25.05),
    (270.48, -24.95), (270.62, -25.12),
    # High galactic latitude (sparse) — 10
    (185.00, 45.00), (185.15, 45.10), (184.85, 44.90), (185.30, 44.95),
    (184.70, 45.05), (185.20, 45.15), (184.75, 44.85), (185.10, 44.92),
    (184.90, 45.08), (185.05, 44.98),
    # Ecliptic plane — 5
    (120.00, 0.00), (120.15, 0.10), (119.85, -0.10), (120.20, 0.05),
    (119.90, -0.05),
    # Southern hemisphere — 5
    (210.00, -30.00), (210.15, -30.10), (209.85, -29.90), (210.20, -30.05),
    (209.90, -29.95),
    # Northern high latitude — 5
    (330.00, 50.00), (330.15, 50.10), (329.85, 49.90), (330.20, 50.05),
    (329.90, 49.95),
    # Additional diverse fields — 25
    (25.00, 15.00), (100.00, 20.00), (175.00, -10.00),
    (250.00, 15.00), (310.00, -5.00), (45.00, -20.00),
    (140.00, 35.00), (215.00, -25.00), (290.00, 40.00),
    (10.00, -35.00), (80.00, 45.00), (160.00, -50.00),
    (235.00, 5.00), (305.00, -30.00), (35.00, 55.00),
    (110.00, -15.00), (195.00, 30.00), (275.00, -40.00),
    (350.00, 10.00), (50.00, -45.00), (130.00, 50.00),
    (205.00, -15.00), (285.00, 25.00), (15.00, -10.00),
    (95.00, 15.00),
]


def main():
    parser = argparse.ArgumentParser(description="Download SDSS star field data")
    parser.add_argument("--output_dir", type=str, default="data/starfields")
    parser.add_argument("--num_pairs", type=int, default=100)
    parser.add_argument("--size", type=int, default=640, help="image size in pixels")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--delay", type=float, default=0.5, help="seconds between requests")
    args = parser.parse_args()

    np.random.seed(args.seed)
    rng = np.random.RandomState(args.seed)

    clean_dir = Path(args.output_dir) / "clean"
    noisy_dir = Path(args.output_dir) / "noisy"
    clean_dir.mkdir(parents=True, exist_ok=True)
    noisy_dir.mkdir(parents=True, exist_ok=True)

    # Ensure we have enough positions
    positions = SKY_POSITIONS.copy()
    while len(positions) < args.num_pairs:
        positions.append((rng.uniform(0, 360), rng.uniform(-60, 60)))

    # ── Download SDSS cutouts ─────────────────────────────────────────
    print("=" * 60)
    print(f"Downloading SDSS DR17 R-band star fields ({args.size}×{args.size} px)")
    print(f"  {min(args.num_pairs, len(positions))} fields to download")
    print("=" * 60)

    clean_paths = []
    success = 0
    for i, (ra, dec) in enumerate(positions[:args.num_pairs]):
        out_path = clean_dir / f"sdss_r_{i:04d}.npy"

        if out_path.exists():
            clean_paths.append(out_path)
            success += 1
            continue

        data = download_sdss_cutout(ra, dec, size_px=args.size)
        if data is not None:
            np.save(out_path, data)
            clean_paths.append(out_path)
            success += 1
            if success % 10 == 0:
                print(f"  [{success:3d}/{args.num_pairs}] ({(ra, dec)})")
        else:
            print(f"  [FAIL] ({ra},{dec}) — retrying with nearby position")
            # Retry with slightly different coordinates
            data = download_sdss_cutout(ra + 0.05, dec + 0.03, size_px=args.size)
            if data is not None:
                np.save(out_path, data)
                clean_paths.append(out_path)
                success += 1

        time.sleep(args.delay)

    print(f"\n  Downloaded: {len(clean_paths)}/{args.num_pairs} clean star field images")

    # ── Generate noisy counterparts ───────────────────────────────────
    print("\n" + "=" * 60)
    print("Generating noisy images with astronomical degradation model...")
    print("=" * 60)

    for i, clean_path in enumerate(clean_paths):
        noisy_path = noisy_dir / clean_path.name
        if noisy_path.exists():
            continue

        clean = np.load(clean_path)
        noisy = simulate_observation(
            clean,
            baseline_noise_std=rng.uniform(0.03, 0.08),
            poisson_scale=rng.uniform(50, 200),
            readout_noise_std=0.005,
            cosmic_ray_rate=rng.uniform(0.0005, 0.002),
            seed=args.seed + i,
        )
        np.save(noisy_path, noisy.astype(np.float32))

    print(f"  Generated {len(clean_paths)} clean/noisy pairs")

    # ── Train/test split ──────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Creating train/test split...")
    print("=" * 60)

    n_train = 4
    n_total = len(clean_paths)
    indices = rng.permutation(n_total)
    train_idx = indices[:n_train]
    test_idx = indices[n_train:]

    import shutil

    for split_name, idx_list in [("train", train_idx), ("test", test_idx)]:
        split_dir = Path(args.output_dir).parent / split_name
        for sub in ["clean", "noisy"]:
            (split_dir / sub).mkdir(parents=True, exist_ok=True)
        for i in idx_list:
            name = clean_paths[i].name
            for sub in ["clean", "noisy"]:
                src = Path(args.output_dir) / sub / name
                dst = split_dir / sub / name
                if src.exists() and not dst.exists():
                    shutil.copy(src, dst)

    print(f"  Train: {len(train_idx)} pairs  →  data/train/")
    print(f"  Test:  {len(test_idx)} pairs  →  data/test/")
    print(f"\nDone. Start training:")
    print(f"  .venv/bin/python3 main.py --mode train --data_dir data/train --num_iters 2000")


if __name__ == "__main__":
    main()
