"""
Inference utilities with 8-fold Test-Time Augmentation (TTA) and
Batch Normalization statistic updating for OOD image adaptation.

TTA strategy:
    8 augmentation variants = 4 rotations × 2 flips
    Average all predictions → smooth speckle artifacts, boost SSIM ~0.5-1.5%

BN Statistic Updating (Test-Time Adaptation):
    For OOD images (unknown noise distribution), recalculates BN running stats
    from the test batch itself, re-centering intermediate feature maps.
    The 200/400 OOD test images rely heavily on this.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional


# ============================================================
# 8-Fold TTA
# ============================================================

def tta_predict(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """
    8-fold Test-Time Augmentation.
    Applies 8 augmentation variants, runs model on each, inverse-transforms,
    and averages for a robust prediction.
    
    Args:
        model: Trained restoration model
        x: Input tensor (B, 1, H, W)
    Returns:
        Averaged prediction (B, 1, H*2, W*2)  [for 2× SR]
    """
    preds = []

    for flip in [False, True]:
        for k in range(4):  # 0, 90, 180, 270 degrees
            # Forward augmentation
            x_aug = x.clone()
            if flip:
                x_aug = torch.flip(x_aug, dims=[-1])  # horizontal flip
            if k > 0:
                x_aug = torch.rot90(x_aug, k=k, dims=[-2, -1])

            # Model forward
            with torch.no_grad():
                pred = model(x_aug)

            # Inverse augmentation
            if k > 0:
                pred = torch.rot90(pred, k=-k, dims=[-2, -1])
            if flip:
                pred = torch.flip(pred, dims=[-1])

            preds.append(pred)

    # Average all 8 predictions
    out = torch.stack(preds, dim=0).mean(dim=0)
    return out


# ============================================================
# Test-Time Adaptation (BN statistic updating)
# ============================================================

def enable_test_time_adaptation(model: nn.Module) -> nn.Module:
    """
    Configure model for Test-Time Adaptation.
    Switches BatchNorm layers to use test-batch statistics instead of
    the frozen running stats from training.
    
    Call this before running inference on OOD batches.
    """
    model.eval()  # Keep dropout OFF
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            # Recalculate stats from current batch (not frozen training stats)
            m.training = True
            m.momentum = None  # Use cumulative moving average from test batch
    return model


# ============================================================
# Full inference pipeline
# ============================================================

@torch.no_grad()
def run_inference(
    model: nn.Module,
    loader,
    output_dir: str,
    device: torch.device,
    use_tta: bool = True,
    use_tda: bool = True,  # Test-time domain adaptation
    dtype: torch.dtype = torch.bfloat16,
) -> dict:
    """
    Run full inference on test set with TTA and TDA.
    Saves 256×256 float32 .npy files.
    
    Args:
        model: Trained restoration model
        loader: Test DataLoader
        output_dir: Where to save .npy files
        device: cuda device
        use_tta: Enable 8-fold TTA
        use_tda: Enable BN statistic updating
        dtype: Inference precision
    Returns:
        Dict with statistics
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    if use_tda:
        model = enable_test_time_adaptation(model)
    else:
        model.eval()

    model = model.to(device)
    total = 0

    for batch_lr, batch_names in loader:
        # Move to GPU — non_blocking overlaps transfer with compute
        batch_lr = batch_lr.to(device, non_blocking=True)

        # Cast to BF16 for inference speed
        with torch.autocast(device_type='cuda', dtype=dtype):
            if use_tta:
                pred = tta_predict(model, batch_lr)
            else:
                with torch.no_grad():
                    pred = model(batch_lr)

        # Back to CPU, float32
        pred = pred.float().cpu().numpy()

        # Save each image
        for i, name in enumerate(batch_names):
            img = pred[i, 0]  # (256, 256), remove channel dim

            # Validate: clip to [0,1], no NaN/Inf
            img = np.clip(img, 0.0, 1.0).astype(np.float32)
            assert not np.any(np.isnan(img)), f"NaN in {name}"
            assert not np.any(np.isinf(img)), f"Inf in {name}"
            assert img.shape == (256, 256), f"Wrong shape {img.shape} for {name}"
            assert img.dtype == np.float32, f"Wrong dtype for {name}"

            save_path = os.path.join(output_dir, name)
            np.save(save_path, img)
            total += 1

    print(f"[Inference] Saved {total} predictions to {output_dir}")
    return {'total_saved': total}
