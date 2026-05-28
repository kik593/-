#!/usr/bin/env python3
"""Evaluate D2D-Astro on test set (34 real SDSS R-band star fields)."""

import sys, time
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from src.d2d import D2D
from src.data_utils import simulate_observation
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model
print("Loading model...")
d2d = D2D(ffanet_channels=64, amdnet_base_channels=32, freeze_stage1=True)
ckpt = torch.load("checkpoints/best.pth", map_location="cpu", weights_only=True)
d2d.stage1.load_state_dict(ckpt["stage1_state"])
d2d.stage2.load_state_dict(ckpt["stage2_state"])
d2d.to(device)
d2d.eval()
it = ckpt.get("iteration", "?")
ls = ckpt.get("loss", ckpt.get("best_loss", 0))
print(f"  Iteration: {it}, Loss: {ls:.6f}")

# Load test images
test_dir = Path("data/test/clean")
test_files = sorted(test_dir.glob("*.npy"))
print(f"\nEvaluating on {len(test_files)} test images...\n")

results = []
for i, f in enumerate(test_files):
    clean = np.load(f)
    noisy = simulate_observation(clean, seed=hash(f.name) % 2**31)

    clean_t = torch.from_numpy(clean).unsqueeze(0).unsqueeze(0).to(device)
    noisy_t = torch.from_numpy(noisy).unsqueeze(0).unsqueeze(0).to(device)

    t0 = time.time()
    with torch.no_grad():
        denoised = d2d(noisy_t).squeeze().cpu().numpy()
    elapsed = time.time() - t0

    p = psnr(clean, denoised, data_range=1.0)
    s = ssim(clean, denoised, data_range=1.0)
    results.append((f.name, p, s, elapsed))

    if (i + 1) % 10 == 0:
        done = results[-10:]
        avg_p = np.mean([r[1] for r in done])
        print(f"[{i+1:3d}/{len(test_files)}] PSNR={avg_p:.1f} dB  ({elapsed:.1f}s/image)")

# Summary
all_psnr = [r[1] for r in results]
all_ssim = [r[2] for r in results]
all_time = [r[3] for r in results]

print(f"\n{'='*60}")
print(f"Test Results ({len(test_files)} real SDSS R-band star fields)")
print(f"{'='*60}")
print(f"PSNR:  {np.mean(all_psnr):.2f} ± {np.std(all_psnr):.2f} dB")
print(f"SSIM:  {np.mean(all_ssim):.4f} ± {np.std(all_ssim):.4f}")
print(f"Time:  {np.mean(all_time):.1f}s/image")
print(f"\nTop 5:")
for name, p, s, _ in sorted(results, key=lambda x: -x[1])[:5]:
    print(f"  {name}: PSNR={p:.2f}  SSIM={s:.4f}")
print(f"\nBottom 5:")
for name, p, s, _ in sorted(results, key=lambda x: x[1])[:5]:
    print(f"  {name}: PSNR={p:.2f}  SSIM={s:.4f}")
