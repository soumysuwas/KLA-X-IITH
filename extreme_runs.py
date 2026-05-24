import os
import sys
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import modal

app = modal.App("kla-extreme-runs")
vol = modal.Volume.from_name("klaxiith", create_if_missing=False)
VOLUME_MOUNT = "/mnt/klaxiith"
CKPT_DIR = f"{VOLUME_MOUNT}/checkpoints"
PRED_DIR = f"{VOLUME_MOUNT}/predictions"
TRAIN_GT_DIR = f"{VOLUME_MOUNT}/train/train/GT"
TRAIN_LR_DIR = f"{VOLUME_MOUNT}/train/train/NoisyLR"
TEST_LR_DIR = f"{VOLUME_MOUNT}/Test_NoisyLR/NoisyLR"

SRC_DIR = os.path.join(os.path.dirname(__file__), "src")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.4.0", "torchvision==0.19.0", "einops==0.8.0",
        "numpy==1.26.4", "scipy==1.13.0", "scikit-image==0.23.2",
        "tqdm==4.66.4", "Pillow==10.3.0",
        extra_options="--extra-index-url https://download.pytorch.org/whl/cu124",
    )
    .add_local_dir(SRC_DIR, remote_path="/app/src")
)

def _s():
    sys.path.insert(0, "/app/src")

def mixup_data(x, y, alpha=0.5):
    """Batch-level MixUp to heavily regularize models."""
    if alpha > 0:
        lam = torch.distributions.Beta(alpha, alpha).sample().item()
    else:
        lam = 1
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    mixed_y = lam * y + (1 - lam) * y[index, :]
    return mixed_x, mixed_y


# ==========================================
# JOB 1: Restormer-Large + MixUp
# ==========================================
@app.function(image=image, gpu="H100", volumes={VOLUME_MOUNT: vol}, timeout=86400, memory=32768)
def train_restormer_large(num_epochs: int = 150):
    _s()
    from models.restormer import Restormer
    from models.losses import CharbonnierLoss
    from dataset import make_train_loader
    device = torch.device("cuda")

    # Restormer Large architecture
    model = Restormer(
        inp_channels=1, out_channels=1,
        dim=64, num_blocks=[4, 6, 6, 8], num_refinement_blocks=4,
        heads=[2, 4, 8, 16], ffn_expansion_factor=2.66, bias=False,
        LayerNorm_type='WithBias', upscale=2
    ).to(device)
    model = model.to(memory_format=torch.channels_last)
    model = torch.compile(model, mode="reduce-overhead")

    loader = make_train_loader(gt_dir=TRAIN_GT_DIR, lr_dir=TRAIN_LR_DIR, batch_size=20, num_workers=8, synthetic_ratio=1.0, use_cutblur=True)
    criterion = CharbonnierLoss(eps=1e-3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.999), weight_decay=1e-4) # Higher WD for large model
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-7)

    best_loss = float('inf')
    save_path = f"{CKPT_DIR}/restormer_large_best.pth"

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        n_b = 0
        for lr_imgs, gt_imgs in tqdm(loader, desc=f"RestLarge Ep {epoch+1}"):
            lr_imgs = lr_imgs.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            gt_imgs = gt_imgs.to(device, non_blocking=True).to(memory_format=torch.channels_last)

            # Every other batch, apply MixUp
            if n_b % 2 == 0:
                lr_imgs, gt_imgs = mixup_data(lr_imgs, gt_imgs, alpha=0.5)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                pred = model(lr_imgs)
                loss = criterion(pred.float(), gt_imgs.float())
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()
            epoch_loss += loss.item()
            n_b += 1
            
        epoch_loss /= n_b
        scheduler.step()
        print(f"[RestLarge] Ep {epoch+1}/{num_epochs} | Loss: {epoch_loss:.6f} | LR: {optimizer.param_groups[0]['lr']:.2e}")
        
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            save_ckpt = {'model': model.state_dict(), 'epoch': epoch+1, 'loss': epoch_loss}
            torch.save(save_ckpt, save_path)
    print(f"[RestLarge] Done. Best: {best_loss:.6f}")


# ==========================================
# JOB 2: NAFNet-Large 
# ==========================================
@app.function(image=image, gpu="H100", volumes={VOLUME_MOUNT: vol}, timeout=86400, memory=32768)
def train_nafnet_large(num_epochs: int = 150):
    _s()
    from models.nafnet import NAFNet
    from models.losses import CharbonnierLoss
    from dataset import make_train_loader
    device = torch.device("cuda")

    # NAFNet Large 
    model = NAFNet(
        img_channel=1, width=64, middle_blk_num=4,
        enc_blk_nums=[2, 2, 4, 8], dec_blk_nums=[2, 2, 2, 2]
    ).to(device)
    model = model.to(memory_format=torch.channels_last)
    model = torch.compile(model, mode="reduce-overhead")

    loader = make_train_loader(gt_dir=TRAIN_GT_DIR, lr_dir=TRAIN_LR_DIR, batch_size=24, num_workers=8, synthetic_ratio=1.0, use_cutblur=True)
    criterion = CharbonnierLoss(eps=1e-3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.999), weight_decay=1e-4) 
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-7)

    best_loss = float('inf')
    save_path = f"{CKPT_DIR}/nafnet_large_best.pth"

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        n_b = 0
        for lr_imgs, gt_imgs in tqdm(loader, desc=f"NAFNetLarge Ep {epoch+1}"):
            lr_imgs = lr_imgs.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            gt_imgs = gt_imgs.to(device, non_blocking=True).to(memory_format=torch.channels_last)

            # MixUp occasionally
            if n_b % 3 == 0:
                lr_imgs, gt_imgs = mixup_data(lr_imgs, gt_imgs, alpha=0.3)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                pred = model(lr_imgs)
                loss = criterion(pred.float(), gt_imgs.float())
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()
            epoch_loss += loss.item()
            n_b += 1
            
        epoch_loss /= n_b
        scheduler.step()
        print(f"[NAFLarge] Ep {epoch+1}/{num_epochs} | Loss: {epoch_loss:.6f} | LR: {optimizer.param_groups[0]['lr']:.2e}")
        
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            save_ckpt = {'model': model.state_dict(), 'epoch': epoch+1, 'loss': epoch_loss}
            torch.save(save_ckpt, save_path)
    print(f"[NAFLarge] Done. Best: {best_loss:.6f}")


# ==========================================
# JOB 3: Restormer-Base (Data Centric)
# ==========================================
@app.function(image=image, gpu="H100", volumes={VOLUME_MOUNT: vol}, timeout=86400, memory=32768)
def train_restormer_base_aug(num_epochs: int = 150):
    """Same base config from Phase 1, but extreme synthetic ratio ensuring non-overfitting."""
    _s()
    from models.restormer import build_restormer_base
    from models.losses import CurriculumLoss
    from dataset import make_train_loader
    device = torch.device("cuda")

    model = build_restormer_base(upscale=2).to(device)
    model = model.to(memory_format=torch.channels_last)
    model = torch.compile(model, mode="reduce-overhead")

    # Extreme synthetic ratio = 3.0 (3x synthetic for every 1 real)
    loader = make_train_loader(gt_dir=TRAIN_GT_DIR, lr_dir=TRAIN_LR_DIR, batch_size=24, num_workers=8, synthetic_ratio=3.0, use_cutblur=True)
    total_steps = len(loader) * num_epochs
    criterion = CurriculumLoss(total_steps=total_steps, phase1_fraction=1.0, use_perceptual=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.999), weight_decay=1e-4) 
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-7)

    best_loss = float('inf')
    save_path = f"{CKPT_DIR}/restormer_aug_best.pth"

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        n_b = 0
        for lr_imgs, gt_imgs in tqdm(loader, desc=f"RestAug Ep {epoch+1}"):
            lr_imgs = lr_imgs.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            gt_imgs = gt_imgs.to(device, non_blocking=True).to(memory_format=torch.channels_last)

            # Heavy MixUp every batch with high intensity
            if n_b % 2 == 0:
                lr_imgs, gt_imgs = mixup_data(lr_imgs, gt_imgs, alpha=1.0)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                pred = model(lr_imgs)
                loss, info = criterion(pred, gt_imgs)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            criterion.step()
            epoch_loss += info['total']
            n_b += 1
            
        epoch_loss /= n_b
        scheduler.step()
        print(f"[RestAug] Ep {epoch+1}/{num_epochs} | Loss: {epoch_loss:.6f} | LR: {optimizer.param_groups[0]['lr']:.2e}")
        
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            save_ckpt = {'model': model.state_dict(), 'epoch': epoch+1, 'loss': epoch_loss}
            torch.save(save_ckpt, save_path)
            vol.commit()
    print(f"[RestAug] Done. Best: {best_loss:.6f}")


# ==========================================
# Final Blind Ensemble
# ==========================================
@app.function(image=image, gpu="H100", volumes={VOLUME_MOUNT: vol}, timeout=3600)
def ensemble_extreme_checkpoints():
    _s()
    import torch, numpy as np
    from models.restormer import Restormer, build_restormer_base
    from models.nafnet import NAFNet
    from dataset import make_test_loader
    from inference import run_inference
    device = torch.device("cuda")
    os.makedirs(PRED_DIR, exist_ok=True)
    loader = make_test_loader(TEST_LR_DIR, batch_size=4, num_workers=4)

    models_cfgs = [
        ("restormer_large", f"{CKPT_DIR}/restormer_large_best.pth", lambda: Restormer(inp_channels=1, out_channels=1, dim=64, num_blocks=[4, 6, 6, 8], num_refinement_blocks=4, heads=[2, 4, 8, 16], ffn_expansion_factor=2.66, LayerNorm_type='WithBias', upscale=2)),
        ("nafnet_large", f"{CKPT_DIR}/nafnet_large_best.pth", lambda: NAFNet(img_channel=1, width=64, middle_blk_num=4, enc_blk_nums=[2, 2, 4, 8], dec_blk_nums=[2, 2, 2, 2])),
        ("restormer_aug", f"{CKPT_DIR}/restormer_aug_best.pth", lambda: build_restormer_base(upscale=2)),
    ]

    all_preds = {}
    for name, ckpt_path, builder in models_cfgs:
        if not os.path.exists(ckpt_path):
            print(f"[Ensemble] SKIP: {ckpt_path} not found")
            continue
        print(f"[Ensemble] Processing {name}")
        model = builder().to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = {k.replace('_orig_mod.', ''): v for k, v in ckpt['model'].items()}
        try:
            model.load_state_dict(state, strict=True)
        except:
            model.load_state_dict(state, strict=False)
        
        pred_dir = f"{PRED_DIR}/{name}"
        run_inference(model, loader, pred_dir, device, use_tta=True, use_tda=False)

        import glob
        for p in glob.glob(f"{pred_dir}/*.npy"):
            fname = os.path.basename(p)
            arr = np.load(p).astype(np.float32)
            if fname not in all_preds:
                all_preds[fname] = []
            all_preds[fname].append(arr)
        del model

    ens_dir = f"{PRED_DIR}/extreme_ensemble"
    os.makedirs(ens_dir, exist_ok=True)
    for fname, arrs in all_preds.items():
        avg = np.mean(np.stack(arrs, axis=0), axis=0).astype(np.float32)
        np.save(f"{ens_dir}/{fname}", np.clip(avg, 0, 1))
    vol.commit()
    print(f"[Ensemble] Saved to {ens_dir}")


@app.local_entrypoint()
def launch_restormer_large():
    train_restormer_large.remote(num_epochs=120)

@app.local_entrypoint()
def launch_nafnet_large():
    train_nafnet_large.remote(num_epochs=120)

@app.local_entrypoint()
def launch_restormer_aug():
    train_restormer_base_aug.remote(num_epochs=120)

@app.local_entrypoint()
def run_ensemble():
    ensemble_extreme_checkpoints.remote()
