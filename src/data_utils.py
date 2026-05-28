"""
Astronomical image data loading and preprocessing for D2D-Astro.

Handles:
  - FITS format: standard astronomical data format
  - PNG/TIFF: converted/visualized star images
  - Image degradation simulation: Poisson + baseline + readout noise
  - Few-shot training augmentation: 90/180/270 rotation, horizontal flip
  - Patch extraction for training
"""

import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


try:
    from astropy.io import fits
    HAS_ASTROPY = True
except ImportError:
    HAS_ASTROPY = False


def _load_image(path: str) -> np.ndarray:
    """Load image from FITS or standard format, return float32 [H, W]."""
    ext = Path(path).suffix.lower()

    if ext in (".fits", ".fit"):
        if not HAS_ASTROPY:
            raise ImportError("astropy required for FITS files: pip install astropy")
        with fits.open(path) as hdul:
            data = hdul[0].data.astype(np.float32)
        # Handle 3D cubes (e.g. multi-extension): take first plane
        if data.ndim == 3:
            data = data[0]
        return data

    elif ext in (".png", ".tif", ".tiff"):
        from PIL import Image
        img = Image.open(path).convert("L")  # grayscale
        return np.array(img, dtype=np.float32) / 255.0

    elif ext == ".npy":
        return np.load(path).astype(np.float32)

    else:
        raise ValueError(f"Unsupported image format: {ext}")


def simulate_observation(clean: np.ndarray,
                         baseline_noise_std: float = 0.05,
                         poisson_scale: float = 100.0,
                         readout_noise_std: float = 0.005,
                         cosmic_ray_rate: float = 0.001,
                         cosmic_ray_intensity: float = 0.8,
                         seed: int = None) -> np.ndarray:
    """
    Simulate a noisy R-band observation from a clean star image.

    Degradation model (from the proposal):
      I(x,y) = Y(x,y) * C(x,y) + B(x,y) + ReadNoise(x,y)

    where:
      Y: true star signal
      C: signal-dependent Poisson shot noise (multiplicative)
      B: diffuse baseline noise (slowly-varying background + system noise)
      ReadNoise: additive Gaussian readout noise

    Args:
        clean: clean star image, values in [0, 1]
        baseline_noise_std: std of the slowly-varying background
        poisson_scale: higher = more photons = less relative Poisson noise
        readout_noise_std: std of Gaussian readout noise
        cosmic_ray_rate: fraction of pixels hit by cosmic rays
        cosmic_ray_intensity: brightness of cosmic ray hits
        seed: random seed for reproducibility

    Returns:
        noisy image with same shape as clean
    """
    rng = np.random.RandomState(seed)

    # 1. Signal-dependent Poisson noise (shot noise)
    signal = clean * poisson_scale
    signal = np.maximum(signal, 0)
    noisy = rng.poisson(signal).astype(np.float32) / poisson_scale

    # 2. Baseline noise: smooth Gaussian field (simplified as i.i.d. Gaussian
    #    scaled to represent slowly-varying background)
    baseline = rng.randn(*clean.shape).astype(np.float32) * baseline_noise_std

    # Perlin-like smooth baseline: apply Gaussian blur for slow variation
    from scipy.ndimage import gaussian_filter
    smooth_baseline = gaussian_filter(baseline, sigma=8.0)
    noisy += smooth_baseline

    # 3. Readout noise
    readout = rng.randn(*clean.shape).astype(np.float32) * readout_noise_std
    noisy += readout

    # 4. Cosmic rays: sparse bright pixels
    cosmic_mask = rng.rand(*clean.shape) < cosmic_ray_rate
    noisy[cosmic_mask] += cosmic_ray_intensity * (1.0 + 0.5 * rng.rand(cosmic_mask.sum()))

    # 5. Satellite trails: occasional diagonal bright streaks
    if rng.rand() < 0.3:  # 30% chance of a satellite trail
        h, w = clean.shape
        x0, y0 = rng.randint(0, w), rng.randint(0, h // 4)
        length = rng.randint(w // 4, w // 2)
        angle = rng.uniform(-30, 30)  # near-horizontal
        for t in range(length):
            x = int(x0 + t * np.cos(np.radians(angle))) % w
            y = int(y0 + t * np.sin(np.radians(angle))) % h
            if 0 <= x < w and 0 <= y < h:
                noisy[y, x] = min(noisy[y, x] + 0.6, 1.0)

    noisy = np.clip(noisy, 0, 1)
    return noisy.astype(np.float32)


class StarDenoiseDataset(Dataset):
    """
    Dataset for few-shot astronomical image denoising.

    Supports:
      - Paired (noisy, clean) data from FITS/PNG files
      - Synthetic data generation from clean images using the degradation model
      - Patch-based training for memory efficiency
    """

    def __init__(self, data_dir: str, mode: str = "train",
                 patch_size: int = 128, stride: int = 64,
                 synthetic: bool = False, augmentation: bool = True):
        """
        Args:
            data_dir: directory containing image pairs
            mode: "train" or "test"
            patch_size: crop size for training patches
            stride: stride for test-time patch extraction
            synthetic: if True, generate noisy from clean using simulate_observation
            augmentation: apply geometric augmentations (train only)
        """
        self.data_dir = Path(data_dir)
        self.mode = mode
        self.patch_size = patch_size
        self.stride = stride
        self.synthetic = synthetic
        self.augmentation = augmentation and mode == "train"

        # Discover image files
        self.clean_dir = self.data_dir / "clean"
        self.noisy_dir = self.data_dir / "noisy"

        if self.clean_dir.exists():
            self.clean_files = sorted(p.name for p in self.clean_dir.iterdir()
                                      if p.suffix.lower() in (".fits", ".fit", ".png",
                                                              ".tif", ".tiff", ".npy"))
        else:
            self.clean_files = []

        if self.noisy_dir.exists() and not synthetic:
            self.noisy_files = sorted(p.name for p in self.noisy_dir.iterdir()
                                      if p.suffix.lower() in (".fits", ".fit", ".png",
                                                              ".tif", ".tiff", ".npy"))
        else:
            self.noisy_files = []

        if not self.clean_files:
            raise FileNotFoundError(f"No images found in {self.clean_dir}")

    def __len__(self) -> int:
        return len(self.clean_files)

    def _apply_augmentation(self, clean: np.ndarray,
                            noisy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Geometric augmentation: 90/180/270 rotation, horizontal flip."""
        k = np.random.randint(0, 4)  # 0, 1, 2, 3 rotations
        if k > 0:
            clean = np.rot90(clean, k=k)
            noisy = np.rot90(noisy, k=k)
        if np.random.rand() > 0.5:
            clean = np.fliplr(clean)
            noisy = np.fliplr(noisy)
        return clean, noisy

    def _extract_patch(self, *images: np.ndarray) -> list[np.ndarray]:
        """Random patch extraction during training."""
        h, w = images[0].shape
        if h < self.patch_size or w < self.patch_size:
            # Pad if image smaller than patch
            pad_h = max(0, self.patch_size - h)
            pad_w = max(0, self.patch_size - w)
            images = [np.pad(img, ((0, pad_h), (0, pad_w)), mode="reflect")
                      for img in images]
            h, w = images[0].shape

        y = np.random.randint(0, h - self.patch_size + 1)
        x = np.random.randint(0, w - self.patch_size + 1)
        return [img[y:y + self.patch_size, x:x + self.patch_size] for img in images]

    def __getitem__(self, idx: int) -> dict:
        clean = _load_image(str(self.clean_dir / self.clean_files[idx]))

        if self.synthetic or not self.noisy_files:
            noisy = simulate_observation(clean, seed=idx + hash(self.mode) % 2**31)
        else:
            noisy = _load_image(str(self.noisy_dir / self.noisy_files[idx]))

        if self.augmentation:
            clean, noisy = self._apply_augmentation(clean, noisy)

        if self.mode == "train":
            clean, noisy = self._extract_patch(clean, noisy)

        # Add channel dimension: [H, W] → [1, H, W]
        # .copy() prevents negative strides from fliplr/rot90
        clean = torch.from_numpy(np.ascontiguousarray(clean)).unsqueeze(0)
        noisy = torch.from_numpy(np.ascontiguousarray(noisy)).unsqueeze(0)

        return {"noisy": noisy, "clean": clean, "filename": self.clean_files[idx]}


def create_dataloaders(data_dir: str, batch_size: int = 2,
                       patch_size: int = 128, num_workers: int = 2,
                       synthetic: bool = False) -> tuple[DataLoader, DataLoader]:
    """Create training and test dataloaders for few-shot learning."""
    # All data in one dir, we split by file count (e.g., first 4 for train)
    all_clean = sorted(Path(data_dir).glob("clean/*"))
    n_train = 4  # Extreme few-shot: 4 training pairs (as per proposal)

    # For test: use all remaining files (or 96 as per proposal)
    train_dataset = StarDenoiseDataset(data_dir, mode="train",
                                       patch_size=patch_size, synthetic=synthetic)
    test_dataset = StarDenoiseDataset(data_dir, mode="test",
                                      patch_size=patch_size, synthetic=synthetic)

    # Override if explicit split exists
    train_dir = Path(data_dir) / ".." / "train"
    test_dir = Path(data_dir) / ".." / "test"
    if train_dir.exists() and test_dir.exists():
        train_dataset = StarDenoiseDataset(str(train_dir), mode="train",
                                           patch_size=patch_size, synthetic=synthetic)
        test_dataset = StarDenoiseDataset(str(test_dir), mode="test",
                                          patch_size=patch_size, synthetic=synthetic)

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers,
                              pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_dataset, batch_size=1,
                             shuffle=False, num_workers=num_workers,
                             pin_memory=torch.cuda.is_available())

    print(f"Train: {len(train_dataset)} images, Test: {len(test_dataset)} images")
    return train_loader, test_loader


if __name__ == "__main__":
    clean = np.zeros((256, 256), dtype=np.float32)
    # Add some fake stars (Gaussian PSF)
    for _ in range(20):
        x, y = np.random.randint(50, 200, 2)
        sigma = np.random.uniform(1.5, 4.0)
        yy, xx = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
        clean += np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2)) * 0.7
    clean = np.clip(clean, 0, 1)

    noisy = simulate_observation(clean, seed=42)

    print(f"Clean: [{clean.min():.4f}, {clean.max():.4f}]")
    print(f"Noisy: [{noisy.min():.4f}, {noisy.max():.4f}]")
