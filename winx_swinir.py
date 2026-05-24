import os, random, time, math, base64
import numpy as np
import pandas as pd
from io import BytesIO
from tqdm import tqdm
from scipy.ndimage import gaussian_filter
from skimage.transform import resize as sk_resize
import glob

import modal

image = modal.Image.debian_slim(python_version="3.11").apt_install(
    "git", "wget"
).env({
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"
}).pip_install(
    "torch", "torchvision", "timm", "einops", "scipy", "scikit-image", "pandas", "tqdm", "gdown"
).run_commands(
    "git clone --depth 1 https://github.com/JingyunLiang/SwinIR.git /SwinIR",
    "wget -O /pretrained_swinir.pth https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x2_PSNR.pth"
)

app = modal.App("klaxiith-winx", image=image)
vol = modal.Volume.from_name("klaxiith", create_if_missing=True)


with image.imports():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader, ConcatDataset


def get_paths():
    TRAIN_NOISY_DIR = "/data/train/train/NoisyLR"
    TRAIN_GT_DIR    = "/data/train/train/GT"
    TEST_NOISY_DIR  = "/data/Test_NoisyLR/NoisyLR"
    WEIGHTS_PATH    = "/pretrained_swinir.pth"
    SUBMISSION_DIR  = "/data/submission_winx"
    os.makedirs(SUBMISSION_DIR, exist_ok=True)
    return TRAIN_NOISY_DIR, TRAIN_GT_DIR, TEST_NOISY_DIR, WEIGHTS_PATH, SUBMISSION_DIR

def degrade_hr(hr, scale=2):
    h, w = hr.shape
    sigma = random.uniform(0.5, 2.0)
    blurred = gaussian_filter(hr, sigma=sigma)
    lr_h, lr_w = h // scale, w // scale
    lr = sk_resize(blurred, (lr_h, lr_w), anti_aliasing=True).astype(np.float32)
    noise_type = random.choice(['gaussian', 'speckle', 'mixed'])
    if noise_type == 'gaussian':
        lr = lr + np.random.normal(0, random.uniform(0.01, 0.08), lr.shape).astype(np.float32)
    elif noise_type == 'speckle':
        lr = lr + lr * np.random.normal(0, random.uniform(0.02, 0.1), lr.shape).astype(np.float32)
    else:
        lr = lr + np.random.normal(0, random.uniform(0.01, 0.05), lr.shape).astype(np.float32)
        lr = lr + lr * np.random.normal(0, random.uniform(0.01, 0.05), lr.shape).astype(np.float32)
    return np.clip(lr, 0, 1).astype(np.float32)

class SyntheticDataset(Dataset):
    def __init__(self, gt_dir, n_synthetic=2000, patch_size=64):
        self.gt_files = sorted(glob.glob(os.path.join(gt_dir, "*.npy")))
        self.n = n_synthetic
        self.patch_size = patch_size
        self._cache = []
        print(f"Loading {len(self.gt_files)} GT files for synthetic generation...")
        for f in tqdm(self.gt_files, desc="GT cache"):
            self._cache.append(np.clip(np.load(f).astype(np.float32), 0, 1))

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        hr = self._cache[idx % len(self._cache)].copy()
        if self.patch_size:
            h, w = hr.shape
            ph = self.patch_size * 2
            i = random.randint(0, h - ph)
            j = random.randint(0, w - ph)
            hr = hr[i:i+ph, j:j+ph]
        lr = degrade_hr(hr, scale=2)
        k = random.randint(0, 3)
        lr = np.rot90(lr, k).copy(); hr = np.rot90(hr, k).copy()
        if random.random() > 0.5:
            lr = np.fliplr(lr).copy(); hr = np.fliplr(hr).copy()
        if random.random() > 0.5:
            lr = np.flipud(lr).copy(); hr = np.flipud(hr).copy()
        return torch.from_numpy(lr).unsqueeze(0), torch.from_numpy(hr).unsqueeze(0)

class RealDataset(Dataset):
    def __init__(self, noisy_dir, gt_dir, augment=True, patch_size=64):
        self.files = sorted(glob.glob(os.path.join(noisy_dir, "*.npy")))
        self.gt_dir = gt_dir
        self.augment = augment
        self.patch_size = patch_size
        self._lr, self._hr = {}, {}
        print(f"Caching {len(self.files)} real pairs...")
        for i, fp in enumerate(tqdm(self.files, desc="Real cache")):
            fn = os.path.basename(fp)
            self._lr[i] = np.clip(np.load(fp).astype(np.float32), 0, 1)
            self._hr[i] = np.clip(np.load(os.path.join(gt_dir, fn)).astype(np.float32), 0, 1)

    def __len__(self):
        return len(self.files) * (4 if self.augment else 1)

    def __getitem__(self, idx):
        i = idx % len(self.files)
        lr = self._lr[i].copy(); hr = self._hr[i].copy()
        if self.augment and self.patch_size:
            h, w = lr.shape
            ph = self.patch_size
            pi = random.randint(0, h - ph)
            pj = random.randint(0, w - ph)
            lr = lr[pi:pi+ph, pj:pj+ph]
            hr = hr[pi*2:(pi+ph)*2, pj*2:(pj+ph)*2]
        if self.augment:
            k = random.randint(0, 3)
            lr = np.rot90(lr, k).copy(); hr = np.rot90(hr, k).copy()
            if random.random() > 0.5:
                lr = np.fliplr(lr).copy(); hr = np.fliplr(hr).copy()
            if random.random() > 0.5:
                lr = np.flipud(lr).copy(); hr = np.flipud(hr).copy()
            if random.random() > 0.6:
                lr = (lr + np.random.normal(0, random.uniform(0.005, 0.025), lr.shape)).astype(np.float32)
                lr = np.clip(lr, 0, 1)
            if random.random() > 0.7:
                lr = gaussian_filter(lr, sigma=random.uniform(0.3, 0.9)).astype(np.float32)
        return torch.from_numpy(lr).unsqueeze(0), torch.from_numpy(hr).unsqueeze(0)

class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps
    def forward(self, pred, target):
        return torch.mean(torch.sqrt((pred - target)**2 + self.eps**2))

class SSIMLoss(nn.Module):
    def __init__(self, window_size=11, sigma=1.5):
        super().__init__()
        self.ws = window_size
        coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        g = torch.exp(-(coords**2) / (2*sigma**2)); g /= g.sum()
        k = (g.unsqueeze(0) * g.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
        self.register_buffer('kernel', k)
    def forward(self, pred, target):
        C1, C2, pad = 0.0001, 0.0009, self.ws // 2
        mu1 = F.conv2d(pred,   self.kernel, padding=pad)
        mu2 = F.conv2d(target, self.kernel, padding=pad)
        mu1sq = mu1**2; mu2sq = mu2**2; mu12 = mu1*mu2
        s1  = F.conv2d(pred*pred,     self.kernel, padding=pad) - mu1sq
        s2  = F.conv2d(target*target, self.kernel, padding=pad) - mu2sq
        s12 = F.conv2d(pred*target,   self.kernel, padding=pad) - mu12
        den = (mu1sq + mu2sq + C1) * (s1 + s2 + C2)
        ssim_map = ((2*mu12 + C1) * (2*s12 + C2)) / (den + 1e-6)
        return 1 - ssim_map.mean()

class EdgeLoss(nn.Module):
    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32).view(1,1,3,3)
        sobel_y = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32).view(1,1,3,3)
        self.register_buffer('sx', sobel_x)
        self.register_buffer('sy', sobel_y)
    def forward(self, pred, target):
        ep = torch.sqrt(F.conv2d(pred,   self.sx, padding=1)**2 + F.conv2d(pred,   self.sy, padding=1)**2 + 1e-6)
        et = torch.sqrt(F.conv2d(target, self.sx, padding=1)**2 + F.conv2d(target, self.sy, padding=1)**2 + 1e-6)
        return F.l1_loss(ep, et)

class HybridLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.charb = CharbonnierLoss()
        self.ssim  = SSIMLoss()
        self.edge  = EdgeLoss()
    def forward(self, pred, target):
        return (0.70 * self.charb(pred, target)
              + 0.20 * self.ssim(pred, target)
              + 0.10 * self.edge(pred, target))

def pad_to_multiple(x, window_size=8):
    _, _, h, w = x.shape
    ph = (window_size - h % window_size) % window_size
    pw = (window_size - w % window_size) % window_size
    return F.pad(x, (0, pw, 0, ph), mode='reflect'), h, w

def forward_swinir(model, x):
    x_pad, h, w = pad_to_multiple(x, 8)
    out = model(x_pad)
    return out[:, :, :h*2, :w*2]


def train_model(model, train_loader, val_loader, epochs=30, lr=2e-4, save_model_path='best_swinir.pth'):
    DEVICE = torch.device('cuda')
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=max(1, 5 * len(train_loader)),
        T_mult=1,
        eta_min=1e-7
    )
    criterion = HybridLoss().to(DEVICE)
    scaler = torch.amp.GradScaler('cuda', enabled=False)
    best_val = float('inf')

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0
        for i, (lr_img, hr_img) in enumerate(train_loader):
            lr_img = lr_img.to(DEVICE, non_blocking=True)
            hr_img = hr_img.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=False):
                pred = forward_swinir(model, lr_img)
                pred = torch.clamp(pred, 0.0, 1.0)
                hr_img = torch.clamp(hr_img, 0.0, 1.0)
                loss = criterion(pred, hr_img)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update()
            scheduler.step()
            train_loss += loss.item()

            if i % 100 == 0:
                print(f"Epoch {epoch} Step {i}/{len(train_loader)} Loss: {loss.item():.4f}")

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for lr_img, hr_img in val_loader:
                lr_img = lr_img.to(DEVICE, non_blocking=True)
                hr_img = hr_img.to(DEVICE, non_blocking=True)
                with torch.amp.autocast('cuda', enabled=False):
                    pred = forward_swinir(model, lr_img)
                    val_loss += criterion(pred, hr_img).item()

        train_loss /= len(train_loader)
        val_loss   /= len(val_loader)

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), save_model_path)
            vol.commit()
            print(f'New best val loss: {best_val:.4f} saved to {save_model_path}')

    return save_model_path

def tta_infer(model, img_np, DEVICE):
    augments = [
        lambda x: x,
        lambda x: np.fliplr(x),
        lambda x: np.flipud(x),
        lambda x: np.rot90(x,  1),
        lambda x: np.rot90(x,  2),
        lambda x: np.rot90(x,  3),
        lambda x: np.fliplr(np.rot90(x, 1)),
        lambda x: np.flipud(np.rot90(x, 1)),
    ]
    inv_augments = [
        lambda x: x,
        lambda x: np.fliplr(x),
        lambda x: np.flipud(x),
        lambda x: np.rot90(x, -1),
        lambda x: np.rot90(x, -2),
        lambda x: np.rot90(x, -3),
        lambda x: np.rot90(np.fliplr(x), -1),
        lambda x: np.rot90(np.flipud(x), -1),
    ]
    batch = np.stack([aug(img_np).copy() for aug in augments])
    t = torch.from_numpy(batch).unsqueeze(1).to(DEVICE)
    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=False):
            out = forward_swinir(model, t).squeeze(1).cpu().numpy()
    return np.mean([inv(out[i]).copy() for i, inv in enumerate(inv_augments)], axis=0).astype(np.float32)

@app.function(gpu="L4", volumes={"/data": vol}, timeout=86400)
def train():
    DEVICE = torch.device('cuda')
    import sys
    sys.path.insert(0, "/SwinIR")
    from models.network_swinir import SwinIR as SwinIRModel

    def build_swinir(weights_path=None):
        model = SwinIRModel(
            upscale=2, in_chans=1, img_size=64, window_size=8, img_range=1.0,
            depths=[6, 6, 6, 6, 6, 6], embed_dim=180, num_heads=[6, 6, 6, 6, 6, 6],
            mlp_ratio=2, upsampler='nearest+conv', resi_connection='1conv'
        )
        if weights_path and os.path.exists(weights_path):
            state = torch.load(weights_path, map_location='cpu')
            state_dict = state.get('params_ema', state.get('params', state))
            if 'conv_first.weight' in state_dict:
                w = state_dict['conv_first.weight']
                if w.shape[1] == 3: state_dict['conv_first.weight'] = w.mean(dim=1, keepdim=True)
            if 'conv_last.weight' in state_dict:
                w = state_dict['conv_last.weight']
                if w.shape[0] == 3: state_dict['conv_last.weight'] = w.mean(dim=0, keepdim=True)
            if 'conv_last.bias' in state_dict:
                b = state_dict['conv_last.bias']
                if b.shape[0] == 3: state_dict['conv_last.bias'] = b.mean().unsqueeze(0)
            model.load_state_dict(state_dict, strict=False)
        return model

    TRAIN_NOISY_DIR, TRAIN_GT_DIR, TEST_NOISY_DIR, WEIGHTS_PATH, SUBMISSION_DIR = get_paths()

    # PHASE 1
    PHASE1_SAVE_PATH = '/data/best_swinir_phase1.pth'
    if not os.path.exists(PHASE1_SAVE_PATH):
        print("Starting Phase 1 (64px, Synthetic + Real)...")
        real_train = RealDataset(TRAIN_NOISY_DIR, TRAIN_GT_DIR, augment=True,  patch_size=64)
        real_val   = RealDataset(TRAIN_NOISY_DIR, TRAIN_GT_DIR, augment=False, patch_size=None)
        
        val_size = int(0.1 * len(real_train.files))
        idxs = list(range(len(real_train.files)))
        train_idxs, val_idxs = idxs[:-val_size]*4, idxs[-val_size:]
        
        train_loader = DataLoader(ConcatDataset([torch.utils.data.Subset(real_train, train_idxs), SyntheticDataset(TRAIN_GT_DIR, n_synthetic=3000, patch_size=64)]), batch_size=12, shuffle=True, num_workers=8, pin_memory=True)
        val_loader   = DataLoader(torch.utils.data.Subset(real_val, val_idxs), batch_size=16, shuffle=False)
        
        model = build_swinir(WEIGHTS_PATH).to(DEVICE)
        train_model(model, train_loader, val_loader, epochs=30, lr=5e-5, save_model_path=PHASE1_SAVE_PATH)

    # PHASE 2
    PHASE2_SAVE_PATH = '/data/best_swinir_phase2.pth'
    if not os.path.exists(PHASE2_SAVE_PATH):
        print("Starting Phase 2 (128px, Synthetic + Real)...")
        real_train = RealDataset(TRAIN_NOISY_DIR, TRAIN_GT_DIR, augment=True,  patch_size=128)
        real_val   = RealDataset(TRAIN_NOISY_DIR, TRAIN_GT_DIR, augment=False, patch_size=None)
        
        val_size = int(0.1 * len(real_train.files))
        idxs = list(range(len(real_train.files)))
        train_idxs, val_idxs = idxs[:-val_size]*4, idxs[-val_size:]
        
        train_loader = DataLoader(ConcatDataset([torch.utils.data.Subset(real_train, train_idxs), SyntheticDataset(TRAIN_GT_DIR, n_synthetic=3000, patch_size=128)]), batch_size=8, shuffle=True, num_workers=8, pin_memory=True)
        val_loader   = DataLoader(torch.utils.data.Subset(real_val, val_idxs), batch_size=8, shuffle=False)
        
        model = build_swinir(PHASE1_SAVE_PATH).to(DEVICE)
        train_model(model, train_loader, val_loader, epochs=30, lr=5e-5, save_model_path=PHASE2_SAVE_PATH)

    # PHASE 3
    PHASE3_SAVE_PATH = '/data/best_swinir_phase3_final.pth'
    if not os.path.exists(PHASE3_SAVE_PATH):
        print("Starting Phase 3 (128px, Real ONLY)...")
        real_train = RealDataset(TRAIN_NOISY_DIR, TRAIN_GT_DIR, augment=True,  patch_size=128)
        real_val   = RealDataset(TRAIN_NOISY_DIR, TRAIN_GT_DIR, augment=False, patch_size=None)
        
        val_size = int(0.1 * len(real_train.files))
        idxs = list(range(len(real_train.files)))
        train_idxs, val_idxs = idxs[:-val_size]*4, idxs[-val_size:]
        
        train_loader = DataLoader(torch.utils.data.Subset(real_train, train_idxs), batch_size=8, shuffle=True, num_workers=8, pin_memory=True)
        val_loader   = DataLoader(torch.utils.data.Subset(real_val, val_idxs), batch_size=8, shuffle=False)
        
        model = build_swinir(PHASE2_SAVE_PATH).to(DEVICE)
        train_model(model, train_loader, val_loader, epochs=2, lr=3e-5, save_model_path=PHASE3_SAVE_PATH)

    print("Training finished! Generating Inferences...")
    
    # Inference with TTA + Enhancement Option (Unsharp Mask)
    def unsharp(img: np.ndarray, amount: float, sigma: float) -> np.ndarray:
        blur = gaussian_filter(img, sigma=sigma)
        return img + amount * (img - blur)

    model = build_swinir(PHASE3_SAVE_PATH).to(DEVICE).eval()
    test_files = sorted(glob.glob(os.path.join(TEST_NOISY_DIR, '*.npy')))
    for fpath in tqdm(test_files, desc='Inference'):
        fname = os.path.basename(fpath)
        lr_img = np.clip(np.load(fpath).astype(np.float32), 0, 1)
        if lr_img.shape != (128, 128):
            lr_img = sk_resize(lr_img, (128, 128), anti_aliasing=True).astype(np.float32)
        
        # WinX Native TTA
        pred = np.clip(tta_infer(model, lr_img, DEVICE), 0, 1).astype(np.float32)
        
        # APPLYING 2nd PLACE ENHANCEMENT: Unsharp Mask directly onto WinX output!
        pred = unsharp(pred, amount=0.25, sigma=1.0)
        pred = np.clip(pred, 0.0, 1.0).astype(np.float32)
        
        np.save(os.path.join(SUBMISSION_DIR, fname), pred)
        
    vol.commit()
    print("WINX Inference Generation Complete.")

@app.local_entrypoint()
def main():
    train.remote()
