#!/usr/bin/env python3
"""Train D2D-Astro on real SDSS R-band star field images (simplified, no DataLoader)."""

import sys, time, random
from datetime import datetime

import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from src.d2d import D2D, WeightedL1Loss
from src.data_utils import simulate_observation

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"

# ── Load real SDSS data ───────────────────────────────────────────
clean_dir = Path("data/train/clean")
clean_files = sorted(clean_dir.glob("*.npy"))
print(f"Training data: {len(clean_files)} real SDSS R-band star fields")

# Load all 4 training images into memory
train_data = []
for f in clean_files:
    clean = np.load(f)
    noisy = simulate_observation(clean, seed=hash(f.name) % 2**31)
    train_data.append((clean, noisy))
    print(f"  {f.name}: clean [{clean.min():.3f},{clean.max():.3f}] noisy [{noisy.min():.3f},{noisy.max():.3f}]")

# ── Create model ─────────────────────────────────────────────────
print("\nBuilding D2D-Astro...")
d2d = D2D(ffanet_channels=64, amdnet_base_channels=32, freeze_stage1=True)
d2d.to(device)
total = sum(p.numel() for p in d2d.parameters() if p.requires_grad)
print(f"  Trainable parameters: {total:,}")
print(f"  Stage1 (FFAnet): frozen")
print(f"  Stage2 (AMDnet): training")

criterion = WeightedL1Loss(alpha=10.0)
optimizer = Adam(d2d.get_trainable_parameters(), lr=1e-4)
scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=2000, T_mult=2, eta_min=1e-6)
# Cycles: 2000 → 4000 → 8000 → ... iterations, each cycle restarts lr=1e-4

log_dir = Path("logs") / datetime.now().strftime("%Y%m%d_%H%M%S")
writer = SummaryWriter(log_dir=str(log_dir))
print(f"TensorBoard log: {log_dir}")

# ── Training loop ────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Continuous training on real SDSS data (Ctrl+C to stop)")
print("=" * 60)

PATCH_SIZE = 128
SAVE_EVERY = 500
CHECKPOINT_PATH = Path("checkpoints/best.pth")
START_ITER = 1
losses = []
best_loss = float("inf")

# Resume from checkpoint if available
if CHECKPOINT_PATH.exists():
    print(f"Resuming from {CHECKPOINT_PATH}")
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    d2d.stage1.load_state_dict(ckpt["stage1_state"])
    d2d.stage2.load_state_dict(ckpt["stage2_state"])
    optimizer.load_state_dict(ckpt["optimizer"])
    START_ITER = ckpt.get("iteration", 0) + 1
    best_loss = ckpt.get("loss", float("inf"))
    print(f"  Iteration: {START_ITER - 1}, best loss: {best_loss:.6f}")

d2d.train()
d2d.stage2.train()

t_start = time.time()
try:
    iteration = START_ITER
    while True:
        idx = random.randint(0, len(train_data) - 1)
        clean, noisy = train_data[idx]
        h, w = clean.shape

        y = random.randint(0, h - PATCH_SIZE)
        x = random.randint(0, w - PATCH_SIZE)
        clean_patch = clean[y:y + PATCH_SIZE, x:x + PATCH_SIZE]
        noisy_patch = noisy[y:y + PATCH_SIZE, x:x + PATCH_SIZE]

        clean_t = torch.from_numpy(clean_patch).unsqueeze(0).unsqueeze(0).to(device)
        noisy_t = torch.from_numpy(noisy_patch).unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            intermediate = d2d.stage1(noisy_t)
        noise_residual = d2d.stage2(intermediate)
        denoised = intermediate - noise_residual

        loss = criterion(denoised, clean_t)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        losses.append(loss.item())

        if iteration % 100 == 0:
            avg_loss = np.mean(losses[-100:])
            elapsed = time.time() - t_start
            lr = scheduler.get_last_lr()[0]
            print(f"[{iteration:6d}] loss={avg_loss:.6f}  lr={lr:.2e}  "
                  f"elapsed={elapsed/60:.0f}m  best={best_loss:.6f}")
            writer.add_scalar("train/loss", avg_loss, iteration)
            writer.add_scalar("train/lr", lr, iteration)

            if iteration % SAVE_EVERY == 0 and avg_loss < best_loss:
                best_loss = avg_loss
                torch.save({
                    "iteration": iteration,
                    "stage1_state": d2d.stage1.state_dict(),
                    "stage2_state": d2d.stage2.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "loss": best_loss,
                }, str(CHECKPOINT_PATH))
                print(f"  -> saved checkpoint (iter {iteration})")

        iteration += 1

except KeyboardInterrupt:
    print(f"\nStopped at iteration {iteration - 1}")
    torch.save({
        "iteration": iteration - 1,
        "stage1_state": d2d.stage1.state_dict(),
        "stage2_state": d2d.stage2.state_dict(),
        "optimizer": optimizer.state_dict(),
        "loss": best_loss,
    }, str(CHECKPOINT_PATH))
    print(f"Checkpoint saved: {CHECKPOINT_PATH}")
    writer.close()

# ── Final evaluation ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("Training complete!")
print("=" * 60)

# Evaluate on the 4 training images
from skimage.metrics import peak_signal_noise_ratio as psnr

d2d.eval()
psnr_vals = []
for i, (clean, noisy) in enumerate(train_data):
    clean_t = torch.from_numpy(clean).unsqueeze(0).unsqueeze(0).to(device)
    noisy_t = torch.from_numpy(noisy).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        denoised = d2d(noisy_t).squeeze().cpu().numpy()
    p = psnr(clean, denoised, data_range=1.0)
    psnr_vals.append(p)
    print(f"  Image {i}: PSNR={p:.2f} dB")

print(f"\nAverage PSNR: {np.mean(psnr_vals):.2f} dB")
print(f"Best loss: {best_loss:.6f}")
print(f"Total time: {time.time() - t_start:.0f}s")
print(f"Model saved: checkpoints/best.pth")
