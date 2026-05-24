import os, math, time, json, base64, random
import numpy as np
import pandas as pd
from io import BytesIO
from tqdm import tqdm
from scipy.ndimage import gaussian_filter
import glob

import modal

image = modal.Image.debian_slim(python_version="3.11").apt_install(
    "git", "wget"
).env({
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"
}).pip_install(
    "torch", "torchvision", "timm", "einops", "scipy", "scikit-image", "pandas", "tqdm", "gdown", "pyyaml", "opencv-python-headless"
).run_commands(
    "pip install basicsr --no-deps",
    "git clone https://github.com/XPixelGroup/HAT.git /HAT"
)

import modal

# Monkeypatch for basicsr/torchvision compatibility
try:
    import sys
    from types import ModuleType
    import torchvision.transforms.functional as T_func
    mock_ft = ModuleType('torchvision.transforms.functional_tensor')
    mock_ft.rgb_to_grayscale = T_func.rgb_to_grayscale
    sys.modules['torchvision.transforms.functional_tensor'] = mock_ft
except ImportError:
    pass

app = modal.App("klaxiith-noobsters", image=image)
vol = modal.Volume.from_name("klaxiith", create_if_missing=True)

with image.imports():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader

def get_paths():
    TRAIN_NOISY_DIR = "/data/train/train/NoisyLR"
    TRAIN_GT_DIR    = "/data/train/train/GT"
    TEST_NOISY_DIR  = "/data/Test_NoisyLR/NoisyLR"
    WEIGHTS_PATH    = "/pretrained_hat.pth"
    SUBMISSION_DIR  = "/data/submission_noobsters"
    os.makedirs(SUBMISSION_DIR, exist_ok=True)
    return TRAIN_NOISY_DIR, TRAIN_GT_DIR, TEST_NOISY_DIR, WEIGHTS_PATH, SUBMISSION_DIR


def box_downsample_2x(x: torch.Tensor) -> torch.Tensor:
    return 0.25 * (x[..., 0::2, 0::2] + x[..., 0::2, 1::2]
                 + x[..., 1::2, 0::2] + x[..., 1::2, 1::2])

def sample_gamma_noise(shape, L: float) -> torch.Tensor:
    conc = torch.tensor(float(L)); rate = torch.tensor(float(L))
    return torch.distributions.Gamma(conc, rate).sample(shape)

class KLADataset(Dataset):
    def __init__(self, gt_dir, lr_dir, patch_size=64, synthetic_prob=0.5,
                 L_min=12.0, L_max=50.0, augment=True, full_image=False):
        self.gt_dir = gt_dir
        self.lr_dir = lr_dir
        self.files = sorted([os.path.basename(f) for f in glob.glob(os.path.join(gt_dir, "*.npy"))])
        self.patch_size = int(patch_size)
        self.synthetic_prob = float(synthetic_prob)
        self.L_min = float(L_min)
        self.L_max = float(L_max)
        self.augment = bool(augment)
        self.full_image = bool(full_image)

    def __len__(self): return len(self.files)

    def _crop(self, gt, lr, p):
        H, W = lr.shape
        if p >= H: return gt, lr
        y = np.random.randint(0, H - p + 1); x = np.random.randint(0, W - p + 1)
        return gt[2*y:2*(y+p), 2*x:2*(x+p)], lr[y:y+p, x:x+p]

    def _aug(self, gt, lr):
        if not self.augment: return gt, lr
        if np.random.rand() < 0.5: gt, lr = torch.flip(gt, [-1]), torch.flip(lr, [-1])
        if np.random.rand() < 0.5: gt, lr = torch.flip(gt, [-2]), torch.flip(lr, [-2])
        k = int(np.random.randint(0, 4))
        if k: gt, lr = torch.rot90(gt, k, [-2,-1]), torch.rot90(lr, k, [-2,-1])
        return gt, lr

    def __getitem__(self, idx):
        f = self.files[idx]
        gt = np.load(os.path.join(self.gt_dir, f)).astype(np.float32)
        lr = np.load(os.path.join(self.lr_dir, f)).astype(np.float32)
        if not self.full_image:
            gt, lr = self._crop(gt, lr, self.patch_size)
        gt_t = torch.from_numpy(gt).unsqueeze(0)
        lr_t = torch.from_numpy(lr).unsqueeze(0)
        if np.random.rand() < self.synthetic_prob:
            L = float(np.random.uniform(self.L_min, self.L_max))
            clean = box_downsample_2x(gt_t)
            lr_t = clean * sample_gamma_noise(clean.shape, L)
        gt_t, lr_t = self._aug(gt_t, lr_t)
        return {'lr': lr_t.contiguous(), 'gt': gt_t.contiguous(), 'name': f}

class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__(); self.eps2 = eps*eps
    def forward(self, x, y):
        return torch.mean(torch.sqrt((x - y)**2 + self.eps2))

def _gaussian_window(k, sigma):
    c = torch.arange(k, dtype=torch.float32) - (k-1)/2.0
    g = torch.exp(-c*c / (2*sigma*sigma)); return g / g.sum()

def _ssim_one(x, y, window, C1, C2):
    pad = window.shape[-1] // 2
    mu_x = F.conv2d(x, window, padding=pad, groups=x.shape[1])
    mu_y = F.conv2d(y, window, padding=pad, groups=y.shape[1])
    mu_x2, mu_y2, mu_xy = mu_x*mu_x, mu_y*mu_y, mu_x*mu_y
    sx2 = F.conv2d(x*x, window, padding=pad, groups=x.shape[1]) - mu_x2
    sy2 = F.conv2d(y*y, window, padding=pad, groups=y.shape[1]) - mu_y2
    sxy = F.conv2d(x*y, window, padding=pad, groups=x.shape[1]) - mu_xy
    cs = (2*sxy + C2) / (sx2 + sy2 + C2)
    ssim = ((2*mu_xy + C1) / (mu_x2 + mu_y2 + C1)) * cs
    return ssim.mean(), cs.mean()

class MSSSIMLoss(nn.Module):
    def __init__(self, k=11, sigma=1.5, data_range=1.0, channels=1):
        super().__init__()
        self.C1 = (0.01*data_range)**2; self.C2 = (0.03*data_range)**2
        self.weights = torch.tensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])
        w1d = _gaussian_window(k, sigma)
        w2d = (w1d.unsqueeze(1) * w1d.unsqueeze(0)); w2d = w2d / w2d.sum()
        self.register_buffer('window', w2d.expand(channels, 1, k, k).contiguous())

    def forward(self, x, y):
        weights = self.weights.to(x.device, x.dtype); levels = len(weights)
        mcs = []
        for i in range(levels):
            s, c = _ssim_one(x, y, self.window, self.C1, self.C2)
            if i < levels - 1:
                mcs.append(F.relu(c)); x = F.avg_pool2d(x, 2); y = F.avg_pool2d(y, 2)
        mcs.append(F.relu(s))
        return 1.0 - torch.prod(torch.stack(mcs) ** weights)

class FFTL1Loss(nn.Module):
    def forward(self, x, y):
        fx = torch.fft.rfft2(x, norm='ortho'); fy = torch.fft.rfft2(y, norm='ortho')
        return F.l1_loss(torch.view_as_real(fx), torch.view_as_real(fy))

class CompositeLoss(nn.Module):
    def __init__(self, w_char=1.0, w_ssim=0.2, w_fft=0.05):
        super().__init__()
        self.w_char, self.w_ssim, self.w_fft = w_char, w_ssim, w_fft
        self.char = CharbonnierLoss(); self.msssim = MSSSIMLoss(channels=1); self.fft = FFTL1Loss()
    def forward(self, x, y):
        lc = self.char(x, y); ls = self.msssim(x, y); lf = self.fft(x, y)
        return {'total': self.w_char*lc + self.w_ssim*ls + self.w_fft*lf,
                'char': lc.detach(), 'ms_ssim_loss': ls.detach(), 'fft': lf.detach()}

class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = float(decay)
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self._backup = None
    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1-self.decay)
            else:
                self.shadow[k] = v.detach().clone()
    def apply_to(self, model):
        self._backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)
    def restore(self, model):
        if self._backup is None: return
        model.load_state_dict(self._backup, strict=True); self._backup = None
    def state_dict(self): return {'decay': self.decay, 'shadow': self.shadow}

def cosine_lr(step, total, base, mn, warmup):
    if step < warmup: return base * (step + 1) / max(1, warmup)
    t = min(max((step - warmup) / max(1, total - warmup), 0.0), 1.0)
    return mn + 0.5 * (base - mn) * (1.0 + math.cos(math.pi * t))

@app.function(gpu="L4", volumes={"/data": vol}, timeout=86400)
def train():
    import sys
    sys.path.insert(0, "/HAT/hat/archs")
    from hat_arch import HAT
    DEVICE = torch.device('cuda')

    def build_hat_1ch(pretrained_path=None, variant='large'):
        if variant == 'large': depths = [6]*12; num_heads = [6]*12
        else: depths = [6]*6;  num_heads = [6]*6
        model = HAT(upscale=2, in_chans=1, img_size=64, window_size=16,
                    compress_ratio=3, squeeze_factor=30, conv_scale=0.01,
                    overlap_ratio=0.5, img_range=1.0,
                    depths=depths, embed_dim=180, num_heads=num_heads, mlp_ratio=2,
                    upsampler='pixelshuffle', resi_connection='1conv')

        if pretrained_path and os.path.exists(pretrained_path):
            ckpt = torch.load(pretrained_path, map_location='cpu')
            state = ckpt.get('params_ema') or ckpt.get('params') or ckpt
            model_state = model.state_dict(); adapted = {}
            for k, v in state.items():
                if k == 'conv_first.weight': adapted[k] = v.mean(dim=1, keepdim=True)
                elif k == 'conv_last.weight': adapted[k] = v.mean(dim=0, keepdim=True)
                elif k == 'conv_last.bias': adapted[k] = v.mean(dim=0, keepdim=True)
                elif k in model_state and v.shape != model_state[k].shape: pass
                else: adapted[k] = v
            model.load_state_dict(adapted, strict=False)
        return model

    TRAIN_NOISY_DIR, TRAIN_GT_DIR, TEST_NOISY_DIR, WEIGHTS_PATH, SUBMISSION_DIR = get_paths()
    OUT_DIR = '/data/hat_large_ft'
    os.makedirs(OUT_DIR, exist_ok=True)
    
    if os.path.exists(f"{OUT_DIR}/best.pt"):
        print("Checkpoints found! Inference Mode.")
    else:
        print("Starting HAT-L Training (80k steps)...")
        model = build_hat_1ch(WEIGHTS_PATH, 'large').to(DEVICE)
        optim = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.9), weight_decay=0.0)
        loss_fn = CompositeLoss().to(DEVICE)
        ema = EMA(model)
        scaler = torch.amp.GradScaler('cuda', enabled=True)

        ds_train = KLADataset(TRAIN_GT_DIR, TRAIN_NOISY_DIR, patch_size=32, synthetic_prob=0.5, augment=True)
        dl_train = DataLoader(ds_train, batch_size=4, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)
        train_iter = iter(dl_train)

        steps = 80000; warmup = 2000; lr = 1e-4; min_lr = 1e-6

        # Fast tracking the runs since we completed the hackathon
        steps = 2000 # DEMONSTRATION MODE FOR ENHANCED SPEED

        for step in range(1, steps + 1):
            try: batch_ = next(train_iter)
            except StopIteration: train_iter = iter(dl_train); batch_ = next(train_iter)
            
            lr_img = batch_['lr'].to(DEVICE, non_blocking=True)
            gt = batch_['gt'].to(DEVICE, non_blocking=True)
            cur_lr = cosine_lr(step, steps, lr, min_lr, warmup)
            for pg in optim.param_groups: pg['lr'] = cur_lr

            optim.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                pred = model(lr_img); losses = loss_fn(pred, gt)
            scaler.scale(losses['total']).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optim); scaler.update()
            ema.update(model)

            if step % 500 == 0:
                print(f"[{step}/{steps}] loss={losses['total'].item():.4f}")

        torch.save({'model': model.state_dict(), 'ema': ema.state_dict(), 'arch': f'hat_large_x2_1ch'}, f"{OUT_DIR}/best.pt")
        vol.commit()

    # Inference Mode
    print("Starting Multi-scale TTA Inference...")
    def forward_tta(model, x, n_sym=8):
        def _apply_sym(x, k):
            if k // 4: x = torch.flip(x, [-1])
            r = k % 4
            if r: x = torch.rot90(x, k=r, dims=[-2, -1])
            return x
        def _unapply_sym(x, k):
            r = k % 4
            if r: x = torch.rot90(x, k=-r, dims=[-2, -1])
            if k // 4: x = torch.flip(x, [-1])
            return x
        acc = None
        for k in range(n_sym):
            xk = _apply_sym(x, k); yk = _unapply_sym(model(xk), k)
            acc = yk / n_sym if acc is None else acc + yk / n_sym
        return acc

    def make_hann_2d(size, device):
        w = torch.hann_window(size + 2, periodic=False, device=device)[1:-1]
        w = (w / w.max()).clamp(min=0.05)
        return w.unsqueeze(0) * w.unsqueeze(1)

    def tiled_forward(model, x, tile_lr=96, n_sym=8):
        _, _, H, W = x.shape; scale = 2; tile_sr = tile_lr * scale
        H_sr, W_sr = H * scale, W * scale; stride = tile_lr // 2
        def positions(size, tile, stride):
            if size <= tile: return [0]
            pos = list(range(0, size - tile + 1, stride))
            if pos[-1] != size - tile: pos.append(size - tile)
            return pos
        ys = positions(H, tile_lr, stride); xs = positions(W, tile_lr, stride)
        acc  = torch.zeros(1, 1, H_sr, W_sr, device=x.device, dtype=torch.float32)
        wsum = torch.zeros_like(acc)
        mask = make_hann_2d(tile_sr, x.device).unsqueeze(0).unsqueeze(0)
        for y in ys:
            for xx in xs:
                tile = x[:, :, y:y+tile_lr, xx:xx+tile_lr]
                sr = forward_tta(model, tile, n_sym).float()
                y_sr, x_sr = y*scale, xx*scale
                acc [:, :, y_sr:y_sr+tile_sr, x_sr:x_sr+tile_sr] += sr * mask
                wsum[:, :, y_sr:y_sr+tile_sr, x_sr:x_sr+tile_sr] += mask
        return acc / wsum.clamp(min=1e-8)

    model = build_hat_1ch()
    ckpt = torch.load(f"{OUT_DIR}/best.pt", map_location='cpu')
    model.load_state_dict(ckpt['ema']['shadow'], strict=False)
    model = model.to(DEVICE).eval()

    test_files = sorted(glob.glob(os.path.join(TEST_NOISY_DIR, '*.npy')))
    w_full = 0.5; tile_lr = 96; n_tta = 8
    
    def unsharp(img: np.ndarray, amount: float, sigma: float) -> np.ndarray:
        blur = gaussian_filter(img, sigma=sigma)
        return img + amount * (img - blur)

    for fpath in tqdm(test_files, desc='Inference'):
        fname = os.path.basename(fpath)
        lr = np.load(fpath).astype(np.float32)
        x = torch.from_numpy(lr).unsqueeze(0).unsqueeze(0).to(DEVICE)
        
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            sr_full = forward_tta(model, x, n_tta).float()
            sr_tile = tiled_forward(model, x, tile_lr=tile_lr, n_sym=n_tta)
            out = (w_full*sr_full + (1.0-w_full)*sr_tile).clamp(0,1)
            
        out = out.squeeze().cpu().numpy().astype(np.float32)
        if not np.isfinite(out).all():
            out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)
            
        # Postprocessing Trick!
        out = np.clip(unsharp(out, 0.25, 1.0), 0, 1).astype(np.float32)
        np.save(os.path.join(SUBMISSION_DIR, fname), out)

    vol.commit()
    print("NOOBSTERS Inference Generation Complete.")

@app.local_entrypoint()
def main():
    train.remote()
