"""
Dataset for KLA x IITH image restoration.

Key features:
1. Dynamic Degradation Pipeline: Applies blur/speckle/noise/downsample in RANDOM ORDER each call
   → turns 3200 static pairs into infinite diversity, handles "any order" challenge
2. CutBlur augmentation: pastes HR patches into LR to force spatially-adaptive restoration
3. NEVER clips values > 1.0 from speckle noise (intentional feature)
4. All DataLoader flags for maximum GPU throughput

Data layout on Modal volume:
  /mnt/klaxiith/train/train/GT/        → 000000.npy ... 003199.npy  (256×256, float32, [0,1])
  /mnt/klaxiith/train/train/NoisyLR/   → 000000.npy ... 003199.npy  (128×128, float32, may exceed [0,1])
  /mnt/klaxiith/Test_NoisyLR/NoisyLR/  → 000000.npy ... 000399.npy  (128×128)
"""

import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import scipy.ndimage as ndimage
from pathlib import Path
from typing import Optional, Tuple


# ============================================================
# Dynamic Degradation Pipeline
# ============================================================

def apply_gaussian_blur(img: np.ndarray, sigma_range: Tuple[float, float] = (0.5, 3.0)) -> np.ndarray:
    """Apply 2D Gaussian blur with random sigma."""
    sigma = random.uniform(*sigma_range)
    return ndimage.gaussian_filter(img, sigma=sigma)


def apply_speckle_noise(img: np.ndarray, alpha_range: Tuple[float, float] = (0.5, 2.5)) -> np.ndarray:
    """
    Apply multiplicative speckle noise.
    IMPORTANT: Do NOT clip values > 1.0 — they are features, not bugs.
    The speckle multiplier comes from a skewed distribution.
    """
    alpha = random.uniform(*alpha_range)
    # Gamma-like distribution: skewed, extends well beyond 1.0
    speckle = np.random.gamma(shape=2.0, scale=alpha / 2.0, size=img.shape).astype(np.float32)
    return img * speckle  # Multiplicative — can push pixels > 1.0


def apply_gaussian_noise(img: np.ndarray, sigma_range: Tuple[float, float] = (0.0, 0.1)) -> np.ndarray:
    """Apply additive Gaussian noise."""
    sigma = random.uniform(*sigma_range)
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    return img + noise


def apply_downsample_2x(img: np.ndarray) -> np.ndarray:
    """2× downsampling via area averaging."""
    h, w = img.shape
    t = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    t = F.avg_pool2d(t, kernel_size=2, stride=2)
    return t.squeeze().numpy()


def synthesize_degraded(gt_img: np.ndarray, must_downsample: bool = True) -> np.ndarray:
    """
    Dynamically apply degradations in RANDOM ORDER to a GT image.
    This is the core "trick" for OOD robustness — the model sees every
    possible permutation of degradations during training.
    
    Args:
        gt_img: Clean GT image (256×256)
        must_downsample: Always include 2× downsampling (required for the task)
    Returns:
        Degraded 128×128 image (values may exceed [0,1] from speckle)
    """
    ops = [
        lambda x: apply_gaussian_blur(x),
        lambda x: apply_speckle_noise(x),
        lambda x: apply_gaussian_noise(x),
    ]
    random.shuffle(ops)

    img = gt_img.copy()
    for op in ops:
        if random.random() > 0.3:  # Not every op every time — adds variety
            img = op(img)

    # Downsample is always last (matches task definition: output is 128×128)
    if must_downsample:
        img = apply_downsample_2x(img)

    return img.astype(np.float32)


# ============================================================
# CutBlur Augmentation
# ============================================================

def cutblur_augment(
    lr: np.ndarray,
    hr: np.ndarray,
    cutblur_prob: float = 0.5,
    cutblur_alpha: float = 0.7,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    CutBlur: paste HR patches into LR image (and vice versa).
    
    Forces the model to:
    1. Not apply uniform global restoration
    2. Reason spatially about which regions need restoration
    3. Not "denoise" already-clean patches
    
    Args:
        lr: (128×128) degraded image
        hr: (256×256) clean GT image
        cutblur_prob: Probability of applying CutBlur
        cutblur_alpha: Determines patch size (larger = bigger patch)
    """
    if random.random() > cutblur_prob:
        return lr, hr

    h_lr, w_lr = lr.shape  # 128, 128
    h_hr, w_hr = hr.shape  # 256, 256
    scale = h_hr // h_lr   # 2

    # Random patch size
    cut_ratio = random.uniform(0.2, cutblur_alpha)
    ch = int(h_lr * cut_ratio)
    cw = int(w_lr * cut_ratio)

    # Random patch position in LR coordinates
    x1 = random.randint(0, h_lr - ch)
    y1 = random.randint(0, w_lr - cw)

    # Corresponding position in HR coordinates
    x1_hr, y1_hr = x1 * scale, y1 * scale
    x2_hr, y2_hr = x1_hr + ch * scale, y1_hr + cw * scale

    lr_aug = lr.copy()
    hr_aug = hr.copy()

    # Downsample HR patch → paste into LR patch position
    hr_patch = hr[x1_hr:x2_hr, y1_hr:y2_hr]
    hr_patch_down = apply_downsample_2x(hr_patch) if hr_patch.shape[0] > 1 else hr_patch
    if hr_patch_down.shape == lr_aug[x1:x1+ch, y1:y1+cw].shape:
        lr_aug[x1:x1+ch, y1:y1+cw] = hr_patch_down

    return lr_aug, hr_aug


# ============================================================
# Training Dataset
# ============================================================

class KLATrainDataset(Dataset):
    """
    Training dataset with:
    - Original 3200 paired (LR, HR) images
    - Dynamic on-the-fly degradation synthesis from GT → extra synthetic pairs
    - CutBlur augmentation
    - Standard geometric augmentations (flip, rot90)
    """
    def __init__(
        self,
        gt_dir: str,
        lr_dir: str,
        synthetic_ratio: float = 1.0,  # Extra synthetic pairs per real pair
        use_cutblur: bool = True,
        use_dynamic_degradation: bool = True,
        patch_size: Optional[int] = None,  # If set, use random crops
    ):
        self.gt_dir = Path(gt_dir)
        self.lr_dir = Path(lr_dir)
        self.use_cutblur = use_cutblur
        self.use_dynamic_degradation = use_dynamic_degradation
        self.synthetic_ratio = synthetic_ratio
        self.patch_size = patch_size

        # Sorted list of file IDs
        self.files = sorted([f.stem for f in self.gt_dir.glob('*.npy')])
        print(f"[Dataset] Found {len(self.files)} paired samples in {gt_dir}")

        # Total virtual dataset size
        self.n_real = len(self.files)
        self.n_synthetic = int(self.n_real * synthetic_ratio)
        self.n_total = self.n_real + self.n_synthetic
        print(f"[Dataset] Total virtual samples: {self.n_total} "
              f"({self.n_real} real + {self.n_synthetic} synthetic)")

    def __len__(self) -> int:
        return self.n_total

    def _load_pair(self, idx: int):
        """Load real pair from disk."""
        file_id = self.files[idx % self.n_real]
        gt = np.load(self.gt_dir / f'{file_id}.npy').astype(np.float32)
        lr = np.load(self.lr_dir / f'{file_id}.npy').astype(np.float32)
        return gt, lr, file_id

    def _geometric_augment(self, lr: np.ndarray, gt: np.ndarray):
        """Random flips and 90° rotations."""
        if random.random() > 0.5:
            lr = lr[::-1, :].copy()
            gt = gt[::-1, :].copy()
        if random.random() > 0.5:
            lr = lr[:, ::-1].copy()
            gt = gt[:, ::-1].copy()
        k = random.randint(0, 3)
        if k > 0:
            lr = np.rot90(lr, k).copy()
            gt = np.rot90(gt, k).copy()
        return lr, gt

    def __getitem__(self, idx: int):
        gt, lr, file_id = self._load_pair(idx % self.n_real)

        # For synthetic samples: regenerate the LR from GT using random degradation order
        if idx >= self.n_real and self.use_dynamic_degradation:
            lr = synthesize_degraded(gt, must_downsample=True)

        # CutBlur augmentation
        if self.use_cutblur:
            lr, gt = cutblur_augment(lr, gt)

        # Geometric augmentations
        lr, gt = self._geometric_augment(lr, gt)

        # To tensors: (H, W) → (1, H, W)
        lr_t = torch.from_numpy(lr).unsqueeze(0)
        gt_t = torch.from_numpy(gt).unsqueeze(0)

        return lr_t, gt_t


# ============================================================
# Test Dataset
# ============================================================

class KLATestDataset(Dataset):
    """Test dataset — no augmentation, just load and yield."""
    def __init__(self, test_dir: str):
        self.test_dir = Path(test_dir)
        self.files = sorted([f for f in self.test_dir.glob('*.npy')])
        print(f"[TestDataset] Found {len(self.files)} test images")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        path = self.files[idx]
        img = np.load(path).astype(np.float32)
        # IMPORTANT: Do NOT clip values > 1.0 from speckle noise
        t = torch.from_numpy(img).unsqueeze(0)  # (1, 128, 128)
        return t, path.name  # Return filename for saving


# ============================================================
# DataLoader Factory
# ============================================================

def make_train_loader(
    gt_dir: str,
    lr_dir: str,
    batch_size: int = 16,
    num_workers: int = 8,
    synthetic_ratio: float = 1.0,
    use_cutblur: bool = True,
) -> DataLoader:
    """
    Optimized DataLoader with all performance flags.
    Eliminates GPU starvation and I/O bottlenecks.
    """
    dataset = KLATrainDataset(
        gt_dir=gt_dir,
        lr_dir=lr_dir,
        synthetic_ratio=synthetic_ratio,
        use_cutblur=use_cutblur,
        use_dynamic_degradation=True,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,           # Page-locked memory → async DMA to GPU
        persistent_workers=True,   # Don't kill/respawn workers every epoch
        prefetch_factor=4,         # Buffer batches ahead of time
        drop_last=True,
    )


def make_test_loader(test_dir: str, batch_size: int = 8, num_workers: int = 4) -> DataLoader:
    dataset = KLATestDataset(test_dir)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )


if __name__ == "__main__":
    # Quick local test (CPU only) to verify shapes
    print("Testing dataset...")
    ds = KLATrainDataset(
        gt_dir="/tmp/test_gt",
        lr_dir="/tmp/test_lr",
    )
    print(f"Dataset size: {len(ds)}")
