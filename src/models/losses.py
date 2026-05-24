"""
Loss functions for image restoration.

Curriculum:
    Phase 1 (0 → 70% of training):  Charbonnier + Perceptual (VGG19)
    Phase 2 (70% → 100%):            Charbonnier + MS-SSIM + FFT Loss

Key decisions:
    - Charbonnier over L2 (MSE): avoids blurry "mean" predictions
    - MS-SSIM: multi-scale, critical for 2× SR where structure changes at multiple frequencies
    - FFT Loss: directly penalizes missing high-frequency detail lost by blur/downsampling
    - Perceptual (VGG): helps hallucinate textures destroyed by downsampling
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from typing import Optional


# ============================================================
# Charbonnier Loss
# ============================================================
class CharbonnierLoss(nn.Module):
    """
    Smooth L1 approximation: sqrt((pred - target)² + ε²)
    Better than L1 (gradient is always defined) and L2 (no blurring).
    """
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        loss = torch.sqrt(diff * diff + self.eps * self.eps)
        return loss.mean()


# ============================================================
# Perceptual Loss (VGG19)
# ============================================================
class PerceptualLoss(nn.Module):
    """
    Feature-space loss using frozen VGG19.
    Helps recover micro-textures destroyed by downsampling.
    Only active during Phase 1 training.
    
    Note: VGG expects 3-channel input, we tile grayscale to 3 channels.
    """
    def __init__(self, feature_layers: list = [3, 8, 17], use_input_norm: bool = True):
        super().__init__()
        vgg = tv_models.vgg19(weights=tv_models.VGG19_Weights.IMAGENET1K_V1)
        features = vgg.features

        self.slice1 = nn.Sequential(*list(features.children())[:4])   # relu1_2
        self.slice2 = nn.Sequential(*list(features.children())[4:9])  # relu2_2
        self.slice3 = nn.Sequential(*list(features.children())[9:18]) # relu3_4

        # Freeze VGG — never trains
        for param in self.parameters():
            param.requires_grad = False

        self.use_input_norm = use_input_norm
        if use_input_norm:
            # ImageNet normalization for VGG
            mean = torch.Tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std  = torch.Tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            self.register_buffer('mean', mean)
            self.register_buffer('std', std)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # pred/target: (B, 1, H, W) grayscale → tile to (B, 3, H, W)
        if pred.shape[1] == 1:
            pred = pred.repeat(1, 3, 1, 1)
            target = target.repeat(1, 3, 1, 1)

        if self.use_input_norm:
            pred = (pred - self.mean) / self.std
            target = (target - self.mean) / self.std

        loss = 0.0
        for slice_net in [self.slice1, self.slice2, self.slice3]:
            pred = slice_net(pred)
            target = slice_net(target)
            loss += F.l1_loss(pred, target)
        return loss / 3.0


# ============================================================
# MS-SSIM Loss
# ============================================================
def _gaussian_kernel(kernel_size: int = 11, sigma: float = 1.5, channels: int = 1) -> torch.Tensor:
    """Create a Gaussian kernel for SSIM computation."""
    x = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
    gauss = torch.exp(-x.pow(2.0) / (2 * sigma ** 2))
    gauss = gauss / gauss.sum()
    kernel_2d = gauss.outer(gauss)
    return kernel_2d.unsqueeze(0).unsqueeze(0).repeat(channels, 1, 1, 1)


def _ssim(pred: torch.Tensor, target: torch.Tensor, kernel: torch.Tensor,
          C1: float = 0.01**2, C2: float = 0.03**2) -> torch.Tensor:
    B, C, H, W = pred.shape
    k = kernel.to(pred.device)

    mu1 = F.conv2d(pred, k, padding=5, groups=C)
    mu2 = F.conv2d(target, k, padding=5, groups=C)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, k, padding=5, groups=C) - mu1_sq
    sigma2_sq = F.conv2d(target * target, k, padding=5, groups=C) - mu2_sq
    sigma12   = F.conv2d(pred * target, k, padding=5, groups=C) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()


class MSSSIMLoss(nn.Module):
    """
    Multi-Scale SSIM loss.
    Better than single-scale SSIM for SR because it measures
    structural similarity at multiple spatial frequencies simultaneously.
    """
    def __init__(self, channels: int = 1, num_scales: int = 3):
        super().__init__()
        self.num_scales = num_scales
        kernel = _gaussian_kernel(channels=channels)
        self.register_buffer('kernel', kernel)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ssim_val = 0.0
        for scale in range(self.num_scales):
            ssim_val += _ssim(pred, target, self.kernel)
            if scale < self.num_scales - 1:
                pred   = F.avg_pool2d(pred,   kernel_size=2, stride=2)
                target = F.avg_pool2d(target, kernel_size=2, stride=2)
        return 1.0 - ssim_val / self.num_scales


# ============================================================
# FFT Frequency Loss
# ============================================================
class FFTLoss(nn.Module):
    """
    Frequency-domain loss.
    Directly penalizes missing high-frequency detail (destroyed by blur/downsampling).
    Computed as L1 distance in frequency domain (magnitude spectrum).

    NOTE: torch.fft.rfft2 does NOT support BFloat16. We explicitly cast to float32
    before the FFT and back, so this works safely inside torch.autocast(bfloat16).
    """
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Cast to float32 — rfft2 requires float32 or float64
        pred_f   = pred.float()
        target_f = target.float()
        pred_fft   = torch.fft.rfft2(pred_f,   norm='ortho')
        target_fft = torch.fft.rfft2(target_f, norm='ortho')
        # Compare magnitude spectrum (most important) + real/imag components
        loss = F.l1_loss(torch.abs(pred_fft), torch.abs(target_fft))
        loss += 0.1 * F.l1_loss(pred_fft.real, target_fft.real)
        loss += 0.1 * F.l1_loss(pred_fft.imag, target_fft.imag)
        return loss


# ============================================================
# Curriculum Loss Manager
# ============================================================
class CurriculumLoss(nn.Module):
    """
    Manages the two-phase training curriculum.

    Phase 1 (steps 0 → phase1_end):
        L = 0.8 × Charbonnier + 0.2 × Perceptual
        Goal: Build sharp geometry and recover textures.

    Phase 2 (steps phase1_end → total_steps):
        L = 0.6 × Charbonnier + 0.3 × (1 - MS_SSIM) + 0.1 × FFT
        Goal: Directly optimize for SSIM leaderboard metric + high-freq recovery.
    """
    def __init__(
        self,
        total_steps: int,
        phase1_fraction: float = 0.70,
        use_perceptual: bool = True,
        device: str = 'cuda',
    ):
        super().__init__()
        self.phase1_end = int(total_steps * phase1_fraction)
        self.total_steps = total_steps
        self.current_step = 0

        self.charbonnier = CharbonnierLoss(eps=1e-3)
        self.fft_loss = FFTLoss()
        self.ms_ssim = MSSSIMLoss(channels=1, num_scales=3)
        self.use_perceptual = use_perceptual

        if use_perceptual:
            self.perceptual = PerceptualLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict]:
        charb = self.charbonnier(pred, target)

        if self.current_step < self.phase1_end:
            # ----- Phase 1 -----
            loss = 0.8 * charb
            if self.use_perceptual:
                perc = self.perceptual(pred, target)
                loss = loss + 0.2 * perc
            else:
                loss = charb  # fallback

            info = {
                'phase': 1,
                'charbonnier': charb.item(),
                'total': loss.item(),
            }
        else:
            # ----- Phase 2 -----
            ssim_l = self.ms_ssim(pred, target)
            fft_l  = self.fft_loss(pred, target)
            loss   = 0.6 * charb + 0.3 * ssim_l + 0.1 * fft_l

            info = {
                'phase': 2,
                'charbonnier': charb.item(),
                'ms_ssim': ssim_l.item(),
                'fft': fft_l.item(),
                'total': loss.item(),
            }

        return loss, info

    def step(self):
        self.current_step += 1

    @property
    def phase(self) -> int:
        return 1 if self.current_step < self.phase1_end else 2


if __name__ == "__main__":
    pred = torch.rand(2, 1, 256, 256)
    gt   = torch.rand(2, 1, 256, 256)

    charb = CharbonnierLoss()
    print("Charbonnier:", charb(pred, gt).item())

    fft = FFTLoss()
    print("FFT:", fft(pred, gt).item())

    ms_ssim = MSSSIMLoss()
    print("MS-SSIM loss:", ms_ssim(pred, gt).item())
