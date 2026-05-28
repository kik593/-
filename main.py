#!/usr/bin/env python3
"""
D2D-Astro: 少样本场景下天文图像的背景噪声消除系统

Usage:
    # Training (few-shot, 4 pairs)
    python main.py --mode train --data_dir data/train --num_iters 2000

    # Evaluation
    python main.py --mode eval --data_dir data/test --ckpt checkpoints/best.pth

    # Generate synthetic data for testing
    python main.py --mode generate --output_dir data/synthetic --num_pairs 100
"""

import argparse
import sys
from pathlib import Path

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from src.d2d import D2D
from src.trainer import Trainer
from src.data_utils import create_dataloaders, simulate_observation


def main():
    parser = argparse.ArgumentParser(description="D2D-Astro: Astronomical Image Denoising")
    parser.add_argument("--mode", type=str, required=True,
                        choices=["train", "eval", "generate"],
                        help="train / eval / generate synthetic data")
    parser.add_argument("--data_dir", type=str, default="data",
                        help="path to dataset directory")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="path to checkpoint for eval or resume")
    parser.add_argument("--output_dir", type=str, default="data/synthetic",
                        help="output directory for synthetic data")
    parser.add_argument("--num_pairs", type=int, default=4,
                        help="number of synthetic pairs to generate")
    parser.add_argument("--num_iters", type=int, default=2000,
                        help="training iterations")
    parser.add_argument("--batch_size", type=int, default=2,
                        help="batch size for training")
    parser.add_argument("--patch_size", type=int, default=128,
                        help="patch size for training")
    parser.add_argument("--log_dir", type=str, default="logs",
                        help="TensorBoard log directory")
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints",
                        help="checkpoint save directory")
    parser.add_argument("--device", type=str, default="cuda",
                        help="device: cuda / cpu")
    args = parser.parse_args()

    # Auto-detect best available device
    if args.device == "cuda" and not torch.cuda.is_available():
        if torch.backends.mps.is_available():
            args.device = "mps"
        else:
            args.device = "cpu"
    device = args.device
    print(f"Device: {device}")

    if args.mode == "generate":
        generate_synthetic_data(args.output_dir, args.num_pairs)
        return

    # Create model
    d2d = D2D(freeze_stage1=True)

    # Load checkpoint if provided
    if args.ckpt:
        print(f"Loading checkpoint: {args.ckpt}")
        ckpt = torch.load(args.ckpt, map_location=device)
        d2d.stage1.load_state_dict(ckpt["stage1_state"])
        d2d.stage2.load_state_dict(ckpt["stage2_state"])
        print(f"  Trained for {ckpt['iteration']} iterations")

    if args.mode == "train":
        train_loader, val_loader = create_dataloaders(
            args.data_dir, batch_size=args.batch_size,
            patch_size=args.patch_size, synthetic=False,
            num_workers=0,  # macOS spawn issues
        )
        trainer = Trainer(d2d, device=device,
                          log_dir=args.log_dir, ckpt_dir=args.ckpt_dir)
        trainer.train(train_loader, num_iters=args.num_iters, val_loader=val_loader)

    elif args.mode == "eval":
        _, test_loader = create_dataloaders(
            args.data_dir, batch_size=1, patch_size=None, synthetic=False,
        )
        trainer = Trainer(d2d, device=device)
        metrics = trainer.evaluate(test_loader)
        print(f"\nEvaluation Results:")
        print(f"  PSNR: {metrics['psnr']:.2f} ± {metrics['psnr_std']:.2f} dB")
        print(f"  SSIM: {metrics['ssim']:.4f} ± {metrics['ssim_std']:.4f}")


def generate_synthetic_data(output_dir: str, num_pairs: int):
    """Generate synthetic noisy/clean image pairs for testing."""
    output_dir = Path(output_dir)
    clean_dir = output_dir / "clean"
    noisy_dir = output_dir / "noisy"
    clean_dir.mkdir(parents=True, exist_ok=True)
    noisy_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating {num_pairs} synthetic pairs...")
    for i in range(num_pairs):
        # Create a clean star field with random stars
        size = 640
        clean = np.zeros((size, size), dtype=np.float32)

        # Random star field: ~50-200 stars with Gaussian PSF
        num_stars = np.random.randint(50, 200)
        for _ in range(num_stars):
            x = np.random.randint(10, size - 10)
            y = np.random.randint(10, size - 10)
            sigma = np.random.uniform(1.2, 5.0)
            brightness = np.random.uniform(0.1, 0.9)
            yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
            star = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
            clean += star * brightness

        clean = np.clip(clean, 0, 1)
        noisy = simulate_observation(clean, seed=i)

        np.save(str(clean_dir / f"star_{i:04d}.npy"), clean)
        np.save(str(noisy_dir / f"star_{i:04d}.npy"), noisy)

        if (i + 1) % 20 == 0:
            print(f"  Generated {i + 1}/{num_pairs} pairs")

    # Also create separate train/test split
    train_dir = output_dir / ".." / "train"
    test_dir = output_dir / ".." / "test"
    # Move first 4 to train, rest to test
    for d in [train_dir / "clean", train_dir / "noisy",
              test_dir / "clean", test_dir / "noisy"]:
        d.mkdir(parents=True, exist_ok=True)

    for i in range(num_pairs):
        src_clean = clean_dir / f"star_{i:04d}.npy"
        src_noisy = noisy_dir / f"star_{i:04d}.npy"
        if i < 4:
            import shutil
            shutil.copy(src_clean, train_dir / "clean" / f"star_{i:04d}.npy")
            shutil.copy(src_noisy, train_dir / "noisy" / f"star_{i:04d}.npy")
        else:
            import shutil
            shutil.copy(src_clean, test_dir / "clean" / f"star_{i:04d}.npy")
            shutil.copy(src_noisy, test_dir / "noisy" / f"star_{i:04d}.npy")

    print(f"Done. Train: {min(4, num_pairs)}, Test: {max(0, num_pairs - 4)}")


if __name__ == "__main__":
    main()
