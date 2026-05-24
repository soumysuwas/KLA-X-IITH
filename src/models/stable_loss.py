"""
Simplified, stable loss for NAFNet-v2.

Root cause analysis of 0.87237 score:
  - Phase 2 loss (MS-SSIM + FFT) over-sharpens and produces high-frequency
    artifacts that hurt SSIM on test images.
  - Curriculum caused best_loss reset on resume → saved wrong checkpoint.

Fix: Single stable loss throughout training:
  L = 0.85 * Charbonnier + 0.15 * (1 - SSIM)

This directly optimizes SSIM (the leaderboard metric) without FFT artifacts,
and without the curriculum instability.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        return torch.sqrt(diff * diff + self.eps * self.eps).mean()


class SSIMLoss(nn.Module):
    """
    Single-scale SSIM loss. Simple, stable, directly matches eval metric.
    Kernel computed once and cached.
    """
    def __init__(self, window_size: int = 11, channels: int = 1):
        super().__init__()
        self.window_size = window_size
        kernel_1d = self._gaussian(window_size, 1.5)
        kernel_2d = kernel_1d.outer(kernel_1d)
        kernel = kernel_2d.unsqueeze(0).unsqueeze(0).repeat(channels, 1, 1, 1)
        self.register_buffer('kernel', kernel)
        self.C1 = 0.01 ** 2
        self.C2 = 0.03 ** 2

    @staticmethod
    def _gaussian(size: int, sigma: float) -> torch.Tensor:
        x = torch.arange(size, dtype=torch.float32) - size // 2
        g = torch.exp(-x.pow(2) / (2 * sigma ** 2))
        return g / g.sum()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Must be float32 for conv — safe inside autocast
        pred_f, target_f = pred.float(), target.float()
        k = self.kernel
        pad = self.window_size // 2
        C = pred_f.shape[1]

        mu1    = F.conv2d(pred_f,   k, padding=pad, groups=C)
        mu2    = F.conv2d(target_f, k, padding=pad, groups=C)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2

        sigma1_sq = F.conv2d(pred_f   * pred_f,   k, padding=pad, groups=C) - mu1_sq
        sigma2_sq = F.conv2d(target_f * target_f, k, padding=pad, groups=C) - mu2_sq
        sigma12   = F.conv2d(pred_f   * target_f, k, padding=pad, groups=C) - mu1 * mu2

        num = (2 * mu1 * mu2 + self.C1) * (2 * sigma12 + self.C2)
        den = (mu1_sq + mu2_sq + self.C1) * (sigma1_sq + sigma2_sq + self.C2)
        return 1.0 - (num / den).mean()


class StableLoss(nn.Module):
    """
    Stable single-phase loss: Charbonnier + SSIM.
    No curriculum, no phase switches, no FFT.
    Directly optimises the leaderboard metric from epoch 1.
    """
    def __init__(self, w_charb: float = 0.85, w_ssim: float = 0.15):
        super().__init__()
        self.charb = CharbonnierLoss(eps=1e-3)
        self.ssim  = SSIMLoss(channels=1)
        self.w_charb = w_charb
        self.w_ssim  = w_ssim

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        loss_charb = self.charb(pred, target)
        loss_ssim  = self.ssim(pred, target)
        total = self.w_charb * loss_charb + self.w_ssim * loss_ssim
        return total, {
            'total':      total.item(),
            'charbonnier': loss_charb.item(),
            'ssim_loss':   loss_ssim.item(),
        }
