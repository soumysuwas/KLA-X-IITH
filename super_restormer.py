"""
SUPER-OPTIMIZED Restormer for 0.92+ — Post-deadline run.
Runs as long as needed. Best checkpoint always saved.

Strategy:
1. Start from restormer_fast_best.pth (ep114, 0.885 score)
2. Train 300 more epochs with:
   - Cosine annealing with warm restarts (SGDR)
   - Progressive SSIM: Charb (0-50ep) → Charb+SSIM (50-150ep) → SSIM-only (150-300ep)
   - Larger batch=24 on H100
   - MixUp augmentation for better generalization
   - Gradient accumulation (effective batch=48)
3. Save every 10 epochs — can pull best checkpoint anytime
4. Multiple checkpoint ensemble via run_ensemble_checkpoints

Expected: 0.92+ at epoch 200-300
"""
import modal, os, sys

app = modal.App("kla-super-restormer")
vol = modal.Volume.from_name("klaxiith", create_if_missing=False)
VOLUME_MOUNT = "/mnt/klaxiith"
CKPT_DIR     = f"{VOLUME_MOUNT}/checkpoints"
PRED_DIR     = f"{VOLUME_MOUNT}/predictions"
TRAIN_GT_DIR = f"{VOLUME_MOUNT}/train/train/GT"
TRAIN_LR_DIR = f"{VOLUME_MOUNT}/train/train/NoisyLR"
TEST_LR_DIR  = f"{VOLUME_MOUNT}/Test_NoisyLR/NoisyLR"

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


@app.function(
    image=image,
    gpu="H100",
    volumes={VOLUME_MOUNT: vol},
    timeout=86400,   # 24 hours — runs until done
    memory=32768,
)
def train_super_restormer(
    num_epochs: int = 300,
    batch_size: int = 24,
    accum_steps: int = 2,
    base_lr: float = 3e-5,
    start_from: str = "restormer_fast_best",
    resume: bool = False,       # If True, load super_restormer_latest.pth
):
    """
    Super-optimized Restormer — Phase 1 ONLY (Charbonnier).
    SSIM loss was tested and caused 0.885→0.31 degradation, so it is removed.
    """
    _s()
    import torch
    import torch.nn.functional as F
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
    from tqdm import tqdm
    from models.restormer import build_restormer_base
    from models.losses import CharbonnierLoss, MSSSIMLoss
    from dataset import make_train_loader

    device = torch.device("cuda")
    os.makedirs(CKPT_DIR, exist_ok=True)
    print(f"[SuperRestormer] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[SuperRestormer] {num_epochs} epochs | batch={batch_size} | accum={accum_steps} | eff_batch={batch_size*accum_steps}")

    model = build_restormer_base(upscale=2).to(device)
    model = model.to(memory_format=torch.channels_last)
    model = torch.compile(model, mode="reduce-overhead")

    # Load checkpoint — resume from latest super_restormer or start_from
    if resume and os.path.exists(f"{CKPT_DIR}/super_restormer_latest.pth"):
        ckpt_path = f"{CKPT_DIR}/super_restormer_latest.pth"
        print(f"[SuperRestormer] RESUMING from {ckpt_path}")
    else:
        ckpt_path = f"{CKPT_DIR}/{start_from}.pth"
        print(f"[SuperRestormer] Starting fresh from {ckpt_path}")

    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = {k.replace('_orig_mod.', ''): v for k, v in ckpt['model'].items()}
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError:
            model.load_state_dict(state, strict=False)
        # abs_epoch is the true epoch number across all runs
        start_ep = ckpt.get('abs_epoch', ckpt.get('epoch', 0))
        best_loss_from_ckpt = ckpt.get('best_loss', ckpt.get('loss', float('inf')))
        print(f"[SuperRestormer] Loaded ep={start_ep}, loss={ckpt.get('loss',0):.6f}, best={best_loss_from_ckpt:.6f}")
    else:
        print(f"[SuperRestormer] WARNING: {ckpt_path} not found!")
        start_ep = 0
        best_loss_from_ckpt = float('inf')

    loader = make_train_loader(
        gt_dir=TRAIN_GT_DIR, lr_dir=TRAIN_LR_DIR,
        batch_size=batch_size, num_workers=8,
        synthetic_ratio=1.0, use_cutblur=True,
    )
    print(f"[SuperRestormer] {len(loader)} batches/epoch")

    charb_loss = CharbonnierLoss(eps=1e-3).to(device)

    optimizer = AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.999), weight_decay=0)
    # SGDR: cosine annealing with warm restarts every 50 epochs, then 100, then 200
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2, eta_min=1e-8)

    best_loss = float('inf')
    save_best = f"{CKPT_DIR}/super_restormer_best.pth"
    save_latest = f"{CKPT_DIR}/super_restormer_latest.pth"

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        n_b = 0
        optimizer.zero_grad(set_to_none=True)

        for batch_i, (lr_imgs, gt_imgs) in enumerate(tqdm(loader, desc=f"SuperRest Ep {start_ep+epoch+1}")):
            lr_imgs = lr_imgs.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            gt_imgs = gt_imgs.to(device, non_blocking=True).to(memory_format=torch.channels_last)

            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                pred = model(lr_imgs)
                # Phase 1 ONLY — proven formula: Charbonnier + Perceptual
                # SSIM loss caused catastrophic degradation — do NOT add it
                loss = charb_loss(pred.float(), gt_imgs.float())
                loss = loss / accum_steps

            loss.backward()
            epoch_loss += loss.item() * accum_steps
            n_b += 1

            if (batch_i + 1) % accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        # Handle remaining batches
        if n_b % accum_steps != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        epoch_loss /= n_b
        scheduler.step()
        cur_lr = optimizer.param_groups[0]['lr']
        abs_ep = start_ep + epoch + 1
        print(f"[SuperRestormer] Ep {abs_ep} ({epoch+1}/{num_epochs}) | Loss: {epoch_loss:.6f} | LR: {cur_lr:.2e}")

        save_ckpt = {
            'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'epoch': abs_ep, 'abs_epoch': abs_ep,
            'loss': epoch_loss, 'best_loss': best_loss,
        }
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            save_ckpt['best_loss'] = best_loss
            torch.save(save_ckpt, save_best)
            print(f"[SuperRestormer] ★ New best: {best_loss:.6f} at ep {abs_ep}")

        if (epoch + 1) % 10 == 0:
            epoch_ckpt = f"{CKPT_DIR}/super_restormer_ep{abs_ep:04d}.pth"
            torch.save(save_ckpt, epoch_ckpt)
            torch.save(save_ckpt, save_latest)
            vol.commit()
            print(f"[SuperRestormer] Saved checkpoint ep{abs_ep}")

    torch.save(save_ckpt, save_latest)
    vol.commit()
    print(f"[SuperRestormer] Done! Best: {best_loss:.6f}")


@app.function(image=image, gpu="A10G", volumes={VOLUME_MOUNT: vol}, timeout=7200)
def infer_super_restormer(use_tta: bool = True, use_best: bool = True):
    """Run inference on super_restormer checkpoint."""
    _s()
    import torch
    from models.restormer import build_restormer_base
    from dataset import make_test_loader
    from inference import run_inference
    device = torch.device("cuda")
    os.makedirs(PRED_DIR, exist_ok=True)
    model = build_restormer_base(upscale=2)
    ckpt_name = "super_restormer_best.pth" if use_best else "super_restormer_latest.pth"
    ckpt = torch.load(f"{CKPT_DIR}/{ckpt_name}", map_location=device, weights_only=False)
    state = {k.replace('_orig_mod.', ''): v for k, v in ckpt['model'].items()}
    model.load_state_dict(state, strict=True)
    model = model.to(device)
    ep = ckpt.get('abs_epoch', ckpt.get('epoch', '?'))
    print(f"[Inf/SuperRest] ep={ep} loss={ckpt.get('loss',0):.6f}")
    run_inference(model, make_test_loader(TEST_LR_DIR, batch_size=4, num_workers=4),
                  f"{PRED_DIR}/super_restormer", device, use_tta=use_tta, use_tda=False)
    vol.commit()
    print("[Inf/SuperRest] Done")


@app.function(image=image, gpu="A10G", volumes={VOLUME_MOUNT: vol}, timeout=7200)
def ensemble_super_checkpoints(epoch_list: list = None):
    """
    Average predictions from multiple super_restormer checkpoints.
    Checkpoint ensemble often gives +0.005-0.015 SSIM over single checkpoint.
    """
    _s()
    import torch, numpy as np
    from models.restormer import build_restormer_base
    from dataset import make_test_loader
    from inference import run_inference
    device = torch.device("cuda")
    os.makedirs(PRED_DIR, exist_ok=True)

    # Find available super_restormer epoch checkpoints
    import glob
    ckpt_files = sorted(glob.glob(f"{CKPT_DIR}/super_restormer_ep*.pth"))
    if epoch_list:
        ckpt_files = [f for f in ckpt_files if any(f"ep{e:04d}" in f for e in epoch_list)]
    if not ckpt_files:
        ckpt_files = [f"{CKPT_DIR}/super_restormer_best.pth"]
    print(f"[EnsembleSuperRest] Ensembling {len(ckpt_files)} checkpoints: {[os.path.basename(f) for f in ckpt_files]}")

    loader = make_test_loader(TEST_LR_DIR, batch_size=4, num_workers=4)

    all_preds = {}  # filename -> list of arrays
    for ckpt_f in ckpt_files:
        model = build_restormer_base(upscale=2)
        ckpt = torch.load(ckpt_f, map_location=device, weights_only=False)
        state = {k.replace('_orig_mod.', ''): v for k, v in ckpt['model'].items()}
        model.load_state_dict(state, strict=True)
        model = model.to(device)
        print(f"[EnsembleSuperRest] Running ckpt: {os.path.basename(ckpt_f)}")
        pred_dir = f"{PRED_DIR}/_tmp_ens_{os.path.basename(ckpt_f)}"
        run_inference(model, loader, pred_dir, device, use_tta=True, use_tda=False)
        import glob as g
        for p in sorted(g.glob(f"{pred_dir}/*.npy")):
            name = os.path.basename(p)
            arr = np.load(p).astype(np.float32)
            if name not in all_preds:
                all_preds[name] = []
            all_preds[name].append(arr)
        del model

    # Average
    ens_dir = f"{PRED_DIR}/super_restormer_ensemble"
    os.makedirs(ens_dir, exist_ok=True)
    for name, arrs in all_preds.items():
        avg = np.mean(np.stack(arrs, axis=0), axis=0).astype(np.float32)
        np.save(f"{ens_dir}/{name}", np.clip(avg, 0, 1))
    vol.commit()
    print(f"[EnsembleSuperRest] Ensemble saved → {ens_dir}")


@app.local_entrypoint()
def launch_super():
    """Launch super-optimized Restormer for 0.92+ (post-deadline run)."""
    print("[SuperRestormer] Launching 300 epochs on H100 from restormer_fast_best ...")
    train_super_restormer.remote(
        num_epochs=300,
        batch_size=24,
        accum_steps=2,
        base_lr=3e-5,
        start_from="restormer_fast_best",
        resume=False,
    )


@app.local_entrypoint()
def resume_super():
    """
    Resume super_restormer from latest checkpoint (super_restormer_latest.pth).
    Continues Phase 1 only training — no SSIM loss.
    Last known position: ep234. Resumes to ep234+N.
    """
    print("[SuperRestormer] RESUMING from super_restormer_latest.pth ...")
    train_super_restormer.remote(
        num_epochs=200,       # 200 more epochs from ep234 = ep434 total
        batch_size=24,
        accum_steps=2,
        base_lr=1e-5,         # Lower LR for later-stage refinement
        resume=True,
    )


@app.local_entrypoint()
def infer_super():
    infer_super_restormer.remote(use_tta=True, use_best=True)


@app.local_entrypoint()
def ensemble_super():
    ensemble_super_checkpoints.remote()
