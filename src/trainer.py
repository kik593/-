"""
Training and evaluation pipeline for D2D-Astro.

Implements the few-shot training strategy from the proposal:
  - Cascaded transfer: freeze FFAnet (stage1), train AMDnet (stage2)
  - Weighted L1 loss with star-pixel emphasis
  - Cosine annealing learning rate schedule
  - PSNR / SSIM evaluation
  - TensorBoard logging
"""

import os
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim

try:
    from .d2d import D2D, WeightedL1Loss
except ImportError:
    from d2d import D2D, WeightedL1Loss


class Trainer:
    """
    Few-shot trainer for D2D-Astro.

    Training strategy (as per proposal):
      - FFAnet (stage1): frozen, provides cross-domain baseline noise removal
      - AMDnet (stage2): trained on 4 pairs with augmented patches
      - Weighted L1 loss: emphasizes faint star pixels
      - Optimizer: Adam, lr=1e-4 → 0 via cosine annealing
      - Iterations: 2000
    """

    def __init__(self, d2d: D2D, device: str = "cuda",
                 log_dir: str = "logs", ckpt_dir: str = "checkpoints"):
        self.d2d = d2d.to(device)
        self.device = device
        self.log_dir = Path(log_dir)
        self.ckpt_dir = Path(ckpt_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.criterion = WeightedL1Loss(alpha=10.0, star_threshold=0.05).to(device)
        self.writer = SummaryWriter(log_dir=str(self.log_dir / datetime.now().strftime("%Y%m%d_%H%M%S")))

        # Only optimize stage2 (AMDnet) — stage1 (FFAnet) is frozen
        self.optimizer = Adam(d2d.get_trainable_parameters(), lr=1e-4)
        self.scheduler = None  # created in train()

    def train(self, train_loader, num_iters: int = 2000,
              val_loader=None, val_every: int = 200,
              save_every: int = 500):
        """
        Train AMDnet (stage2) with frozen FFAnet (stage1).

        Args:
            train_loader: DataLoader for few-shot training data
            num_iters: total training iterations (default 2000, as in proposal)
            val_loader: optional validation DataLoader
            val_every: evaluate every N iterations
            save_every: save checkpoint every N iterations
        """
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=num_iters, eta_min=0)
        self.d2d.train()
        self.d2d.stage2.train()

        data_iter = iter(train_loader)
        best_psnr = 0.0
        losses = []

        for iteration in range(1, num_iters + 1):
            # Reload data iterator for few-shot cycling
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)

            noisy = batch["noisy"].to(self.device)
            clean = batch["clean"].to(self.device)

            # Forward: stage1 (no grad) → stage2 (trainable)
            with torch.no_grad():
                intermediate = self.d2d.stage1(noisy)

            noise_residual = self.d2d.stage2(intermediate)
            denoised = intermediate - noise_residual

            loss = self.criterion(denoised, clean)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

            losses.append(loss.item())

            if iteration % 50 == 0:
                avg_loss = np.mean(losses[-50:])
                lr = self.scheduler.get_last_lr()[0]
                self.writer.add_scalar("train/loss", avg_loss, iteration)
                self.writer.add_scalar("train/lr", lr, iteration)
                print(f"[{iteration:5d}/{num_iters}] loss={avg_loss:.6f}  lr={lr:.2e}")

            # Validation
            if val_loader and iteration % val_every == 0:
                metrics = self.evaluate(val_loader, max_samples=10)
                self.writer.add_scalar("val/psnr", metrics["psnr"], iteration)
                self.writer.add_scalar("val/ssim", metrics["ssim"], iteration)
                print(f"  VAL | PSNR={metrics['psnr']:.2f}  SSIM={metrics['ssim']:.4f}")

                if metrics["psnr"] > best_psnr:
                    best_psnr = metrics["psnr"]
                    self._save_checkpoint("best.pth", iteration, metrics)

            # Checkpoint
            if iteration % save_every == 0:
                self._save_checkpoint(f"iter_{iteration}.pth", iteration)

        # Final save
        self._save_checkpoint("final.pth", num_iters)
        self.writer.close()
        print(f"\nTraining complete. Best PSNR: {best_psnr:.2f} dB")

    @torch.no_grad()
    def evaluate(self, loader, max_samples: int = None) -> dict:
        """Evaluate PSNR and SSIM on test set."""
        self.d2d.eval()

        psnr_vals, ssim_vals = [], []
        for i, batch in enumerate(loader):
            if max_samples and i >= max_samples:
                break

            noisy = batch["noisy"].to(self.device)
            clean = batch["clean"].to(self.device)

            denoised = self.d2d(noisy)

            # Convert to numpy for metric computation
            for j in range(denoised.shape[0]):
                pred = denoised[j, 0].cpu().numpy()
                gt = clean[j, 0].cpu().numpy()

                # Dynamic range = 1.0 (normalized images)
                psnr_vals.append(compute_psnr(gt, pred, data_range=1.0))
                ssim_vals.append(compute_ssim(gt, pred, data_range=1.0,
                                              channel_axis=None))

        self.d2d.train()
        self.d2d.stage2.train()

        return {
            "psnr": float(np.mean(psnr_vals)) if psnr_vals else 0.0,
            "ssim": float(np.mean(ssim_vals)) if ssim_vals else 0.0,
            "psnr_std": float(np.std(psnr_vals)) if psnr_vals else 0.0,
            "ssim_std": float(np.std(ssim_vals)) if ssim_vals else 0.0,
        }

    def _save_checkpoint(self, filename: str, iteration: int,
                         metrics: dict = None):
        path = self.ckpt_dir / filename
        torch.save({
            "iteration": iteration,
            "stage1_state": self.d2d.stage1.state_dict(),
            "stage2_state": self.d2d.stage2.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler else None,
            "metrics": metrics,
        }, path)
        print(f"  Saved: {path}")


class MetricsTracker:
    """Compute and log per-noise-type metrics for detailed evaluation."""

    @staticmethod
    @torch.no_grad()
    def evaluate_detailed(d2d: D2D, loader, device: str = "cuda",
                          noise_types: list[str] = None) -> dict:
        """
        Evaluate on different noise subsets as described in the proposal:
          - Baseline noise: SL (stray light), SSN (system noise)
          - High-brightness noise: ST (satellite trails), DS (diffraction spikes), CRH (cosmic rays)
        """
        d2d.eval()
        d2d.to(device)

        results = {"overall": {"psnr": 0.0, "ssim": 0.0, "count": 0}}
        if noise_types:
            for nt in noise_types:
                results[nt] = {"psnr": 0.0, "ssim": 0.0, "count": 0}

        all_psnr = []
        for batch in loader:
            noisy = batch["noisy"].to(device)
            clean = batch["clean"].to(device)
            denoised = d2d(noisy)

            for j in range(denoised.shape[0]):
                pred = denoised[j, 0].cpu().numpy()
                gt = clean[j, 0].cpu().numpy()
                psnr = compute_psnr(gt, pred, data_range=1.0)
                ssim = compute_ssim(gt, pred, data_range=1.0, channel_axis=None)
                all_psnr.append(psnr)

                results["overall"]["psnr"] += psnr
                results["overall"]["ssim"] += ssim
                results["overall"]["count"] += 1

        # Compute averages
        for key in results:
            if results[key]["count"] > 0:
                results[key]["psnr"] /= results[key]["count"]
                results[key]["ssim"] /= results[key]["count"]

        results["overall"]["psnr_std"] = float(np.std(all_psnr))

        d2d.train()
        return results


if __name__ == "__main__":
    from torch.utils.data import DataLoader

    device = "cuda" if torch.cuda.is_available() else "cpu"

    d2d = D2D(freeze_stage1=True)
    trainer = Trainer(d2d, device=device)

    class DummyDataset:
        def __len__(self): return 4
        def __getitem__(self, i):
            return {"noisy": torch.randn(1, 128, 128), "clean": torch.randn(1, 128, 128)}

    loader = DataLoader(DummyDataset(), batch_size=2)

    trainer.train(loader, num_iters=10, val_every=5)
    print("Smoke test passed.")
