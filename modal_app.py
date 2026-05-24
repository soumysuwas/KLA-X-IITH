"""
Modal App — KLA x IITH Image Restoration (Modal 1.x compatible)

All heavy compute runs on Modal cloud. Local machine only runs `modal run`.

Architecture Tracks:
    A: NAFNet-Small  → A100-80GB  → ~45min → safe submission
    B: Restormer-B   → A100-80GB  → ~3-4h  → high-accuracy submission

Usage from local machine (uv venv active):
    # Train NAFNet (Track A):
    modal run modal_app.py::train_nafnet

    # Train Restormer (Track B):
    modal run modal_app.py::train_restormer

    # Run inference + TTA for NAFNet checkpoint:
    modal run modal_app.py::run_inference_nafnet

    # Run inference + TTA for Restormer checkpoint:
    modal run modal_app.py::run_inference_restormer

    # List checkpoints saved to volume:
    modal run modal_app.py::list_checkpoints
"""

import modal
import os

# ============================================================
# Modal App + Volume
# ============================================================

app = modal.App("kla-iith-restoration")

# Persistent storage volume — dataset + checkpoints + predictions
vol = modal.Volume.from_name("klaxiith", create_if_missing=False)
VOLUME_MOUNT = "/mnt/klaxiith"

# Paths inside the volume
TRAIN_GT_DIR  = f"{VOLUME_MOUNT}/train/train/GT"
TRAIN_LR_DIR  = f"{VOLUME_MOUNT}/train/train/NoisyLR"
TEST_LR_DIR   = f"{VOLUME_MOUNT}/Test_NoisyLR/NoisyLR"
CKPT_DIR      = f"{VOLUME_MOUNT}/checkpoints"
PRED_DIR      = f"{VOLUME_MOUNT}/predictions"

SRC_DIR = os.path.join(os.path.dirname(__file__), "src")

# ============================================================
# Container Image — src/ is baked in via add_local_dir
# ============================================================

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.4.0",
        "torchvision==0.19.0",
        "einops==0.8.0",
        "numpy==1.26.4",
        "scipy==1.13.0",
        "scikit-image==0.23.2",
        "tqdm==4.66.4",
        "Pillow==10.3.0",
        extra_options="--extra-index-url https://download.pytorch.org/whl/cu124",
    )
    .add_local_dir(SRC_DIR, remote_path="/app/src")
)


def _setup():
    """Called inside container — add /app/src to Python path."""
    import sys
    sys.path.insert(0, "/app/src")


# ============================================================
# Track A: NAFNet Training
# ============================================================

@app.function(
    image=image,
    gpu="A100-80GB",
    volumes={VOLUME_MOUNT: vol},
    timeout=7200,
    memory=32768,
)
def train_nafnet(
    num_epochs: int = 150,
    batch_size: int = 32,
    lr: float = 2e-4,
    synthetic_ratio: float = 1.0,
    resume: bool = False,
):
    """Train NAFNet-Small on A100-80GB. Track A — fast baseline."""
    _setup()
    import torch
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from tqdm import tqdm

    from models.nafnet import build_nafnet_small
    from models.losses import CurriculumLoss
    from dataset import make_train_loader

    device = torch.device("cuda")
    os.makedirs(CKPT_DIR, exist_ok=True)

    print(f"[NAFNet] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[NAFNet] Epochs: {num_epochs}, Batch: {batch_size}")

    # Model setup
    model = build_nafnet_small(upscale=2).to(device)
    model = model.to(memory_format=torch.channels_last)  # ~15-20% speedup for convs
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[NAFNet] Parameters: {n_params:,}")

    # torch.compile: fuses ops, eliminates Python overhead → 50-100% speedup
    model = torch.compile(model, mode="reduce-overhead")

    # Optimized DataLoader — eliminates all GPU starvation
    loader = make_train_loader(
        gt_dir=TRAIN_GT_DIR,
        lr_dir=TRAIN_LR_DIR,
        batch_size=batch_size,
        num_workers=8,
        synthetic_ratio=synthetic_ratio,
        use_cutblur=True,
    )

    total_steps = len(loader) * num_epochs
    criterion = CurriculumLoss(total_steps=total_steps, use_perceptual=True)
    criterion = criterion.to(device)

    optimizer = AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

    # Optionally resume from checkpoint
    start_epoch = 0
    ckpt_path = f"{CKPT_DIR}/nafnet_latest.pth"
    if resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        raw_state = ckpt['model']
        # Strip _orig_mod. prefix added by torch.compile when saving
        state = {k.replace('_orig_mod.', ''): v for k, v in raw_state.items()}
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as e:
            print(f"[NAFNet] strict=True failed ({e}), trying strict=False")
            model.load_state_dict(state, strict=False)
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = ckpt['epoch'] + 1
        criterion.current_step = ckpt.get('step', 0)
        print(f"[NAFNet] Resumed from epoch {start_epoch}, loss={ckpt.get('loss', 0):.6f}")
    elif resume:
        print(f"[NAFNet] No checkpoint at {ckpt_path}, starting fresh")

    best_loss = float('inf')

    for epoch in range(start_epoch, num_epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for lr_imgs, gt_imgs in tqdm(loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            # non_blocking: overlaps CPU→GPU transfer with GPU compute
            lr_imgs = lr_imgs.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            gt_imgs = gt_imgs.to(device, non_blocking=True).to(memory_format=torch.channels_last)

            optimizer.zero_grad(set_to_none=True)  # Faster than .zero_grad()

            # BF16: 2-3× speedup + safe for speckle values >1.0 (unlike FP16 which overflows)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                pred = model(lr_imgs)
                loss, info = criterion(pred, gt_imgs)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            criterion.step()

            epoch_loss += info['total']
            n_batches += 1

        epoch_loss /= n_batches
        scheduler.step()

        print(f"[NAFNet] Epoch {epoch+1:03d}/{num_epochs} | "
              f"Loss: {epoch_loss:.6f} | Phase: {criterion.phase} | "
              f"LR: {scheduler.get_last_lr()[0]:.2e}")

        # Save best + periodic checkpoints
        save_ckpt = {
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'epoch': epoch,
            'step': criterion.current_step,
            'loss': epoch_loss,
        }

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(save_ckpt, f"{CKPT_DIR}/nafnet_best.pth")
            print(f"[NAFNet] ★ New best: {best_loss:.6f}")

        if epoch % 10 == 0:
            torch.save(save_ckpt, ckpt_path)
            vol.commit()  # Flush to persistent storage

    torch.save(save_ckpt, ckpt_path)
    vol.commit()
    print(f"[NAFNet] Training complete. Best loss: {best_loss:.6f}")


# ============================================================
# Track B: Restormer Training
# ============================================================

@app.function(
    image=image,
    gpu="A100-80GB",
    volumes={VOLUME_MOUNT: vol},
    timeout=21600,
    memory=32768,
)
def train_restormer(
    num_epochs: int = 200,
    batch_size: int = 16,
    lr: float = 3e-4,
    synthetic_ratio: float = 1.5,
    resume: bool = False,
):
    """Train Restormer-Base on A100-80GB. Track B — high accuracy."""
    _setup()
    import torch
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from tqdm import tqdm

    from models.restormer import build_restormer_base
    from models.losses import CurriculumLoss
    from dataset import make_train_loader

    device = torch.device("cuda")
    os.makedirs(CKPT_DIR, exist_ok=True)

    print(f"[Restormer] GPU: {torch.cuda.get_device_name(0)}")

    model = build_restormer_base(upscale=2).to(device)
    model = model.to(memory_format=torch.channels_last)
    print(f"[Restormer] Parameters: {sum(p.numel() for p in model.parameters()):,}")
    model = torch.compile(model, mode="reduce-overhead")

    loader = make_train_loader(
        gt_dir=TRAIN_GT_DIR,
        lr_dir=TRAIN_LR_DIR,
        batch_size=batch_size,
        num_workers=8,
        synthetic_ratio=synthetic_ratio,
        use_cutblur=True,
    )

    total_steps = len(loader) * num_epochs
    criterion = CurriculumLoss(total_steps=total_steps, use_perceptual=True)
    criterion = criterion.to(device)

    optimizer = AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

    start_epoch = 0
    ckpt_path = f"{CKPT_DIR}/restormer_latest.pth"
    if resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        raw_state = ckpt['model']
        state = {k.replace('_orig_mod.', ''): v for k, v in raw_state.items()}
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as e:
            print(f"[Restormer] strict=True failed ({e}), trying strict=False")
            model.load_state_dict(state, strict=False)
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = ckpt['epoch'] + 1
        criterion.current_step = ckpt.get('step', 0)
        print(f"[Restormer] Resumed from epoch {start_epoch}, loss={ckpt.get('loss', 0):.6f}")
    elif resume:
        print(f"[Restormer] No checkpoint at {ckpt_path}, starting fresh")

    best_loss = float('inf')

    for epoch in range(start_epoch, num_epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for lr_imgs, gt_imgs in tqdm(loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            lr_imgs = lr_imgs.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            gt_imgs = gt_imgs.to(device, non_blocking=True).to(memory_format=torch.channels_last)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                pred = model(lr_imgs)
                loss, info = criterion(pred, gt_imgs)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            criterion.step()

            epoch_loss += info['total']
            n_batches += 1

        epoch_loss /= n_batches
        scheduler.step()

        print(f"[Restormer] Epoch {epoch+1:03d}/{num_epochs} | "
              f"Loss: {epoch_loss:.6f} | Phase: {criterion.phase}")

        save_ckpt = {
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'epoch': epoch,
            'step': criterion.current_step,
            'loss': epoch_loss,
        }

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(save_ckpt, f"{CKPT_DIR}/restormer_best.pth")
            print(f"[Restormer] ★ New best: {best_loss:.6f}")

        if epoch % 10 == 0:
            torch.save(save_ckpt, ckpt_path)
            vol.commit()

    torch.save(save_ckpt, ckpt_path)
    vol.commit()
    print(f"[Restormer] Training complete. Best loss: {best_loss:.6f}")


# ============================================================
# Inference Functions
# ============================================================

@app.function(
    image=image,
    gpu="A10G",   # Cheaper GPU for inference only
    volumes={VOLUME_MOUNT: vol},
    timeout=3600,
)
def run_inference_nafnet(use_tta: bool = True, use_best: bool = True):
    """Run NAFNet inference with 8-fold TTA + BN adaptation. Saves to volume."""
    _setup()
    import torch

    from models.nafnet import build_nafnet_small
    from dataset import make_test_loader
    from inference import run_inference

    device = torch.device("cuda")
    os.makedirs(PRED_DIR, exist_ok=True)

    model = build_nafnet_small(upscale=2)
    ckpt_name = "nafnet_best.pth" if use_best else "nafnet_latest.pth"
    ckpt_path = f"{CKPT_DIR}/{ckpt_name}"

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Train first!")

    ckpt = torch.load(ckpt_path, map_location=device)
    state = {k.replace('_orig_mod.', ''): v for k, v in ckpt['model'].items()}
    model.load_state_dict(state, strict=True)
    model = model.to(device)
    print(f"[Inference/NAFNet] Loaded epoch {ckpt.get('epoch')}, loss={ckpt.get('loss', '?'):.6f}")

    loader = make_test_loader(TEST_LR_DIR, batch_size=8, num_workers=4)
    pred_dir = f"{PRED_DIR}/nafnet"
    run_inference(model, loader, pred_dir, device, use_tta=use_tta, use_tda=True)
    vol.commit()
    print(f"[Inference/NAFNet] ✅ Done → {pred_dir}")


@app.function(
    image=image,
    gpu="A10G",
    volumes={VOLUME_MOUNT: vol},
    timeout=3600,
)
def run_inference_restormer(use_tta: bool = True, use_best: bool = True):
    """Run Restormer inference with 8-fold TTA + BN adaptation."""
    _setup()
    import torch

    from models.restormer import build_restormer_base
    from dataset import make_test_loader
    from inference import run_inference

    device = torch.device("cuda")
    os.makedirs(PRED_DIR, exist_ok=True)

    model = build_restormer_base(upscale=2)
    ckpt_name = "restormer_best.pth" if use_best else "restormer_latest.pth"
    ckpt_path = f"{CKPT_DIR}/{ckpt_name}"

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Train first!")

    ckpt = torch.load(ckpt_path, map_location=device)
    state = {k.replace('_orig_mod.', ''): v for k, v in ckpt['model'].items()}
    model.load_state_dict(state, strict=True)
    model = model.to(device)
    print(f"[Inference/Restormer] Loaded epoch {ckpt.get('epoch')}")

    loader = make_test_loader(TEST_LR_DIR, batch_size=4, num_workers=4)
    pred_dir = f"{PRED_DIR}/restormer"
    run_inference(model, loader, pred_dir, device, use_tta=use_tta, use_tda=True)
    vol.commit()
    print(f"[Inference/Restormer] ✅ Done → {pred_dir}")


# ============================================================
# Track A-v3: NAFNet-Small + H100, Phase1-ONLY, synthetic data
# ~35 min for 200 epochs. The PROVEN formula fixed. Target: 0.91+
# ============================================================

@app.function(
    image=image,
    gpu="H100",
    volumes={VOLUME_MOUNT: vol},
    timeout=7200,
    memory=32768,
)
def train_nafnet_v3(
    num_epochs: int = 200,
    batch_size: int = 32,
    lr: float = 2e-4,
    synthetic_ratio: float = 1.0,
    resume: bool = False,
):
    """
    NAFNet-v3: The DEFINITIVE fix. Target 0.91+

    What gave 0.87237: NAFNet-Small Phase1 (Charb+Percep) + synthetic_ratio=1.0.
    What destroyed score: Phase2 flip at ep105 → FFT artifacts, dropped to 0.78.
    Fix: phase1_fraction=1.0 → NEVER triggers Phase 2.
    H100 is 3-4x faster than A100 → 200 epochs in ~35 min.
    """
    _setup()
    import torch
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from tqdm import tqdm
    from models.nafnet import build_nafnet_small
    from models.losses import CurriculumLoss
    from dataset import make_train_loader

    device = torch.device("cuda")
    os.makedirs(CKPT_DIR, exist_ok=True)
    print(f"[NAFNet-v3] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[NAFNet-v3] Epochs: {num_epochs} | Batch: {batch_size} | Synthetic: {synthetic_ratio}")

    model = build_nafnet_small(upscale=2).to(device)
    model = model.to(memory_format=torch.channels_last)
    print(f"[NAFNet-v3] Parameters: {sum(p.numel() for p in model.parameters()):,}")
    model = torch.compile(model, mode="reduce-overhead")

    loader = make_train_loader(
        gt_dir=TRAIN_GT_DIR, lr_dir=TRAIN_LR_DIR,
        batch_size=batch_size, num_workers=8,
        synthetic_ratio=synthetic_ratio, use_cutblur=True,
    )
    n_batches = len(loader)
    total_steps = n_batches * num_epochs
    print(f"[NAFNet-v3] {n_batches} batches/ep | {total_steps} total steps")

    criterion = CurriculumLoss(
        total_steps=total_steps, phase1_fraction=1.0, use_perceptual=True
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

    start_epoch = 0
    best_loss = float('inf')
    ckpt_path = f"{CKPT_DIR}/nafnet_v3_latest.pth"

    if resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = {k.replace('_orig_mod.', ''): v for k, v in ckpt['model'].items()}
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError:
            model.load_state_dict(state, strict=False)
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = ckpt['epoch'] + 1
        best_loss = ckpt.get('best_loss', float('inf'))
        criterion.current_step = ckpt.get('step', 0)
        print(f"[NAFNet-v3] Resumed ep {start_epoch}, best={best_loss:.6f}")

    for epoch in range(start_epoch, num_epochs):
        model.train()
        epoch_loss, n_b = 0.0, 0
        for lr_imgs, gt_imgs in tqdm(loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            lr_imgs = lr_imgs.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            gt_imgs = gt_imgs.to(device, non_blocking=True).to(memory_format=torch.channels_last)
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
        print(f"[NAFNet-v3] Epoch {epoch+1:03d}/{num_epochs} | "
              f"Loss: {epoch_loss:.6f} | Phase: {criterion.phase} | "
              f"LR: {scheduler.get_last_lr()[0]:.2e}")
        save_ckpt = {
            'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(), 'epoch': epoch,
            'loss': epoch_loss, 'best_loss': best_loss, 'step': criterion.current_step,
        }
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            save_ckpt['best_loss'] = best_loss
            torch.save(save_ckpt, f"{CKPT_DIR}/nafnet_v3_best.pth")
            print(f"[NAFNet-v3] ★ New best: {best_loss:.6f}")
        if (epoch + 1) % 10 == 0:
            torch.save(save_ckpt, ckpt_path)
            vol.commit()

    torch.save(save_ckpt, ckpt_path)
    vol.commit()
    print(f"[NAFNet-v3] Complete. Best: {best_loss:.6f}")


@app.function(image=image, gpu="A10G", volumes={VOLUME_MOUNT: vol}, timeout=3600)
def run_inference_nafnet_v3(use_tta: bool = True):
    _setup()
    import torch
    from models.nafnet import build_nafnet_small
    from dataset import make_test_loader
    from inference import run_inference
    device = torch.device("cuda")
    os.makedirs(PRED_DIR, exist_ok=True)
    model = build_nafnet_small(upscale=2)
    ckpt_path = f"{CKPT_DIR}/nafnet_v3_best.pth"
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = {k.replace('_orig_mod.', ''): v for k, v in ckpt['model'].items()}
    model.load_state_dict(state, strict=True)
    model = model.to(device)
    print(f"[Inf/v3] ep={ckpt.get('epoch')} loss={ckpt.get('loss',0):.6f}")
    run_inference(model, make_test_loader(TEST_LR_DIR, batch_size=8, num_workers=4),
                  f"{PRED_DIR}/nafnet_v3", device, use_tta=use_tta, use_tda=False)
    vol.commit()
    print("[Inf/v3] Done")


# ============================================================
# Track B-fast: Restormer on H100, Phase1-only, 120 epochs
# ~2.5h on H100. Target: 0.92+
# ============================================================

@app.function(
    image=image,
    gpu="H100",
    volumes={VOLUME_MOUNT: vol},
    timeout=14400,
    memory=32768,
)
def train_restormer_fast(
    num_epochs: int = 120,
    batch_size: int = 16,
    lr: float = 3e-4,
    synthetic_ratio: float = 1.0,
    resume: bool = False,
):
    """Restormer on H100, Phase1-only. 120 epochs ~2.5h."""
    _setup()
    import torch
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from tqdm import tqdm
    from models.restormer import build_restormer_base
    from models.losses import CurriculumLoss
    from dataset import make_train_loader

    device = torch.device("cuda")
    os.makedirs(CKPT_DIR, exist_ok=True)
    print(f"[Restormer-fast] GPU: {torch.cuda.get_device_name(0)}")

    model = build_restormer_base(upscale=2).to(device)
    model = model.to(memory_format=torch.channels_last)
    print(f"[Restormer-fast] Params: {sum(p.numel() for p in model.parameters()):,}")
    model = torch.compile(model, mode="reduce-overhead")

    loader = make_train_loader(
        gt_dir=TRAIN_GT_DIR, lr_dir=TRAIN_LR_DIR, batch_size=batch_size,
        num_workers=8, synthetic_ratio=synthetic_ratio, use_cutblur=True,
    )
    n_batches = len(loader)
    total_steps = n_batches * num_epochs
    criterion = CurriculumLoss(
        total_steps=total_steps, phase1_fraction=1.0, use_perceptual=True
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

    start_epoch = 0
    best_loss = float('inf')
    ckpt_path = f"{CKPT_DIR}/restormer_fast_latest.pth"

    if resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = {k.replace('_orig_mod.', ''): v for k, v in ckpt['model'].items()}
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError:
            model.load_state_dict(state, strict=False)
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = ckpt['epoch'] + 1
        best_loss = ckpt.get('best_loss', float('inf'))
        criterion.current_step = ckpt.get('step', 0)
        print(f"[Restormer-fast] Resumed ep {start_epoch}, best={best_loss:.6f}")

    for epoch in range(start_epoch, num_epochs):
        model.train()
        epoch_loss, n_b = 0.0, 0
        for lr_imgs, gt_imgs in tqdm(loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            lr_imgs = lr_imgs.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            gt_imgs = gt_imgs.to(device, non_blocking=True).to(memory_format=torch.channels_last)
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
        print(f"[Restormer-fast] Epoch {epoch+1:03d}/{num_epochs} | Loss: {epoch_loss:.6f}")
        save_ckpt = {
            'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(), 'epoch': epoch,
            'loss': epoch_loss, 'best_loss': best_loss, 'step': criterion.current_step,
        }
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            save_ckpt['best_loss'] = best_loss
            torch.save(save_ckpt, f"{CKPT_DIR}/restormer_fast_best.pth")
            print(f"[Restormer-fast] ★ New best: {best_loss:.6f}")
        if (epoch + 1) % 10 == 0:
            torch.save(save_ckpt, ckpt_path)
            vol.commit()

    torch.save(save_ckpt, ckpt_path)
    vol.commit()
    print(f"[Restormer-fast] Done. Best: {best_loss:.6f}")


@app.function(image=image, gpu="A10G", volumes={VOLUME_MOUNT: vol}, timeout=3600)
def run_inference_restormer_fast(use_tta: bool = True):
    _setup()
    import torch
    from models.restormer import build_restormer_base
    from dataset import make_test_loader
    from inference import run_inference
    device = torch.device("cuda")
    os.makedirs(PRED_DIR, exist_ok=True)
    model = build_restormer_base(upscale=2)
    ckpt_path = f"{CKPT_DIR}/restormer_fast_best.pth"
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = {k.replace('_orig_mod.', ''): v for k, v in ckpt['model'].items()}
    model.load_state_dict(state, strict=True)
    model = model.to(device)
    print(f"[Inf/Restormer-fast] ep={ckpt.get('epoch')} loss={ckpt.get('loss',0):.6f}")
    run_inference(model, make_test_loader(TEST_LR_DIR, batch_size=4, num_workers=4),
                  f"{PRED_DIR}/restormer_fast", device, use_tta=use_tta, use_tda=False)
    vol.commit()
    print("[Inf/Restormer-fast] Done")


# ============================================================
# Track A-v2: NAFNet-Base, Stable Loss, No CutBlur
# ============================================================

@app.function(
    image=image,
    gpu="A10G",            # 24GB — enough for NAFNet-Base batch=8
    volumes={VOLUME_MOUNT: vol},
    timeout=14400,
    memory=16384,
)
def train_nafnet_v2(
    num_epochs: int = 300,
    batch_size: int = 8,   # Safe for NAFNet-Base (116M params) on 24GB
    lr: float = 1e-3,
    resume: bool = False,
):
    """
    NAFNet-v2 fixes for scoring >0.9:
      - NAFNet-Base (64ch, 12 middle blocks) — 4× more capacity than Small
      - Stable Charbonnier+SSIM loss (no curriculum flip, no FFT artifacts)
      - No CutBlur (hurts heavy-degradation restoration)
      - No dynamic re-degradation (train on REAL pairs only — avoids distribution mismatch)
      - Warmup LR schedule: 10 epoch linear warmup → cosine decay
      - Proper best_loss tracking (not reset on resume)
      - 300 epochs for full convergence
    """
    _setup()
    import torch
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from tqdm import tqdm

    from models.nafnet import build_nafnet_base
    from models.stable_loss import StableLoss
    from dataset import make_train_loader

    device = torch.device("cuda")
    os.makedirs(CKPT_DIR, exist_ok=True)

    print(f"[NAFNet-v2] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[NAFNet-v2] Epochs: {num_epochs}, Batch: {batch_size}")

    model = build_nafnet_base(upscale=2).to(device)
    model = model.to(memory_format=torch.channels_last)
    print(f"[NAFNet-v2] Parameters: {sum(p.numel() for p in model.parameters()):,}")
    # Use 'default' mode — 'reduce-overhead' uses CUDA graphs that buffer too much memory
    model = torch.compile(model, mode="default")

    # REAL pairs only — no synthetic re-degradation, no CutBlur
    # Training on the actual NoisyLR→GT mapping = closest distribution to test
    loader = make_train_loader(
        gt_dir=TRAIN_GT_DIR,
        lr_dir=TRAIN_LR_DIR,
        batch_size=batch_size,
        num_workers=8,
        synthetic_ratio=0.0,   # No synthetic — real pairs only
        use_cutblur=False,     # No CutBlur — hurts heavy degradation
    )
    print(f"[NAFNet-v2] Batches/epoch: {len(loader)}")

    criterion = StableLoss(w_charb=0.85, w_ssim=0.15).to(device)
    optimizer = AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=1e-4)

    # Cosine annealing with linear warmup (first 10 epochs)
    warmup_epochs = 10
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs - warmup_epochs, eta_min=1e-6)

    start_epoch = 0
    best_loss = float('inf')
    ckpt_path = f"{CKPT_DIR}/nafnet_v2_latest.pth"

    if resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        raw_state = ckpt['model']
        state = {k.replace('_orig_mod.', ''): v for k, v in raw_state.items()}
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as e:
            print(f"[NAFNet-v2] strict=True failed, trying strict=False: {e}")
            model.load_state_dict(state, strict=False)
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = ckpt['epoch'] + 1
        best_loss   = ckpt.get('best_loss', float('inf'))   # ← restore best, not reset!
        print(f"[NAFNet-v2] Resumed from epoch {start_epoch}, best_loss={best_loss:.6f}")
    elif resume:
        print(f"[NAFNet-v2] No checkpoint found, starting fresh")

    for epoch in range(start_epoch, num_epochs):
        # Linear warmup: scale LR from lr/10 → lr over first 10 epochs
        if epoch < warmup_epochs:
            warmup_factor = (epoch + 1) / warmup_epochs
            for pg in optimizer.param_groups:
                pg['lr'] = lr * warmup_factor

        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for lr_imgs, gt_imgs in tqdm(loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            lr_imgs = lr_imgs.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            gt_imgs = gt_imgs.to(device, non_blocking=True).to(memory_format=torch.channels_last)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                pred = model(lr_imgs)
                loss, info = criterion(pred, gt_imgs)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()

            epoch_loss += info['total']
            n_batches += 1

        epoch_loss /= n_batches
        if epoch >= warmup_epochs:
            scheduler.step()

        cur_lr = optimizer.param_groups[0]['lr']
        print(f"[NAFNet-v2] Epoch {epoch+1:03d}/{num_epochs} | "
              f"Loss: {epoch_loss:.6f} | SSIM_L: {info['ssim_loss']:.4f} | LR: {cur_lr:.2e}")

        save_ckpt = {
            'model':     model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'epoch':     epoch,
            'loss':      epoch_loss,
            'best_loss': best_loss,   # ← carry forward so resume doesn't reset
        }

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            save_ckpt['best_loss'] = best_loss
            torch.save(save_ckpt, f"{CKPT_DIR}/nafnet_v2_best.pth")
            print(f"[NAFNet-v2] ★ New best: {best_loss:.6f}")

        if (epoch + 1) % 20 == 0:
            torch.save(save_ckpt, ckpt_path)
            vol.commit()

    torch.save(save_ckpt, ckpt_path)
    vol.commit()
    print(f"[NAFNet-v2] Training complete. Best loss: {best_loss:.6f}")


@app.function(
    image=image,
    gpu="A10G",
    volumes={VOLUME_MOUNT: vol},
    timeout=3600,
)
def run_inference_nafnet_v2(use_tta: bool = True, use_best: bool = True):
    """Inference for NAFNet-v2 with 8-fold TTA."""
    _setup()
    import torch

    from models.nafnet import build_nafnet_base
    from dataset import make_test_loader
    from inference import run_inference

    device = torch.device("cuda")
    os.makedirs(PRED_DIR, exist_ok=True)

    model = build_nafnet_base(upscale=2)
    ckpt_name = "nafnet_v2_best.pth" if use_best else "nafnet_v2_latest.pth"
    ckpt_path = f"{CKPT_DIR}/{ckpt_name}"

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Not found: {ckpt_path} — train first!")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = {k.replace('_orig_mod.', ''): v for k, v in ckpt['model'].items()}
    model.load_state_dict(state, strict=True)
    model = model.to(device)
    print(f"[Inference/v2] Loaded epoch {ckpt.get('epoch')}, loss={ckpt.get('loss', 0):.6f}")

    loader = make_test_loader(TEST_LR_DIR, batch_size=8, num_workers=4)
    pred_dir = f"{PRED_DIR}/nafnet_v2"
    run_inference(model, loader, pred_dir, device, use_tta=use_tta, use_tda=False)
    vol.commit()
    print(f"[Inference/v2] ✅ Done → {pred_dir}")


# ============================================================
# Utilities
# ============================================================

@app.function(
    image=modal.Image.debian_slim(),
    volumes={VOLUME_MOUNT: vol},
    timeout=120,
)
def list_checkpoints():
    """List all checkpoints and predictions saved to the volume."""
    print("\n=== Checkpoints ===")
    if os.path.exists(CKPT_DIR):
        for f in sorted(os.listdir(CKPT_DIR)):
            size_mb = os.path.getsize(f"{CKPT_DIR}/{f}") / 1e6
            print(f"  {f:40s}  {size_mb:.1f} MB")
    else:
        print("  (none yet)")

    print("\n=== Predictions ===")
    if os.path.exists(PRED_DIR):
        for subdir in sorted(os.listdir(PRED_DIR)):
            path = f"{PRED_DIR}/{subdir}"
            if os.path.isdir(path):
                n = len([f for f in os.listdir(path) if f.endswith('.npy')])
                print(f"  {subdir}/  ({n}/400 .npy files)")
    else:
        print("  (none yet)")


@app.local_entrypoint()
def main():
    print("""
KLA x IITH Restoration — Modal App (v1.2.6)

Commands:
  modal run modal_app.py::train_nafnet              # Track A: NAFNet fresh start
  modal run modal_app.py::resume_nafnet             # Resume NAFNet from checkpoint
  modal run modal_app.py::train_restormer           # Track B: Restormer on A100-80GB
  modal run modal_app.py::run_inference_nafnet      # NAFNet + 8-fold TTA inference
  modal run modal_app.py::run_inference_restormer   # Restormer + 8-fold TTA inference
  modal run modal_app.py::list_checkpoints          # List volume contents

Download predictions locally:
  modal volume get klaxiith predictions/nafnet/ ./predictions/nafnet/
  python submit_kaggle.py --pred-dir ./predictions/nafnet
""")


@app.local_entrypoint()
def resume_nafnet():
    """Resume NAFNet training from nafnet_latest.pth checkpoint."""
    print("[Resume] Launching NAFNet resume from epoch 105 ...")
    train_nafnet.remote(
        num_epochs=150,
        batch_size=32,
        lr=2e-4,
        synthetic_ratio=1.0,
        resume=True,
    )

@app.local_entrypoint()
def resume_restormer():
    """Resume Restormer training from restormer_latest.pth checkpoint."""
    print("[Resume] Launching Restormer resume from latest checkpoint ...")
    train_restormer.remote(
        num_epochs=200,
        batch_size=16,
        lr=3e-4,
        synthetic_ratio=1.5,
        resume=True,
    )


@app.local_entrypoint()
def launch_nafnet_v2():
    """
    Launch NAFNet-v2 — bigger model, stable loss, fixes 0.87 root causes.
    Expected to score >0.90 vs the 0.87 from v1.
    """
    print("[NAFNet-v2] Launching on A10G ...")
    train_nafnet_v2.remote(
        num_epochs=300,
        batch_size=8,
        lr=1e-3,
        resume=False,
    )


@app.local_entrypoint()
def launch_nafnet_v3():
    """
    NAFNet-v3: H100, Phase1-only (NEVER Phase2), synthetic data.
    The PROVEN formula from 0.87237 run but fixed and extended to 200 epochs.
    Expected to score 0.91+. Completes in ~35-40 min.
    """
    print("[NAFNet-v3] Launching on H100 ...")
    train_nafnet_v3.remote(
        num_epochs=200,
        batch_size=32,
        lr=2e-4,
        synthetic_ratio=1.0,
        resume=False,
    )


@app.local_entrypoint()
def launch_restormer_fast():
    """
    Restormer-fast: H100, Phase1-only, 120 epochs, synthetic data.
    Expected to score 0.92+. Completes in ~2.5h.
    """
    print("[Restormer-fast] Launching on H100 ...")
    train_restormer_fast.remote(
        num_epochs=120,
        batch_size=16,
        lr=3e-4,
        synthetic_ratio=1.0,
        resume=False,
    )
