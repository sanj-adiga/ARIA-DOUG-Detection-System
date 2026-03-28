import os
import sys
import time

sys.path.append(os.path.dirname(__file__))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset_visdrone_cc_patches import VisDroneCCPatches
from model_csrnet import CSRNetLite

ROOT = "../VisDrone2020-CC"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def print_vram():
    """Print current VRAM usage so we can verify GPU is being used."""
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  VRAM: {alloc:.2f}GB allocated / {reserved:.2f}GB reserved / {total:.1f}GB total")


@torch.no_grad()
def eval_mae(model, loader, dev, use_amp=False, channels_last=False):
    model.eval()
    mae = 0.0
    n = 0

    for imgs, dens in loader:
        imgs = imgs.to(dev, non_blocking=True)
        dens = dens.to(dev, non_blocking=True)

        if channels_last and dev.type == "cuda":
            imgs = imgs.contiguous(memory_format=torch.channels_last)

        if use_amp and dev.type == "cuda":
            with torch.amp.autocast("cuda"):
                pred = model(imgs)
        else:
            pred = model(imgs)

        pred_cnt = pred.sum(dim=[1, 2, 3])
        gt_cnt = dens.sum(dim=[1, 2, 3])

        mae += (pred_cnt - gt_cnt).abs().sum().item()
        n += imgs.size(0)

    return mae / max(1, n)


def main():
    dev = get_device()
    print("Using device:", dev)
    is_windows = sys.platform.startswith("win")

    # -------------------------
    # Performance flags
    # -------------------------
    use_amp = dev.type == "cuda"
    use_channels_last = dev.type == "cuda"
    use_compile = False         # disabled: causes issues on Windows
    clip_grads = False          # not needed with plain SmoothL1
    validate_every = 5          # faster total training time than validating every epoch
    log_every_batches = 20      # print intra-epoch progress so training never looks "stuck"

    if dev.type == "cuda":
        # Good for fixed image sizes like your 384x384 patches
        torch.backends.cudnn.benchmark = True

        # RTX 3080 is Ampere -> TF32 can help matmul/conv throughput
        torch.set_float32_matmul_precision("high")
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda.matmul, "allow_tf32"):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends, "cudnn") and hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = True

        print("cuDNN benchmarking enabled")
        print("TF32 enabled")
        print("Mixed precision enabled")
        if use_channels_last:
            print("Channels-last enabled")
        if use_compile:
            print("torch.compile enabled")

    train_seqs = os.path.join(ROOT, "splits", "train_seqs.txt")
    val_seqs = os.path.join(ROOT, "splits", "val_seqs.txt")

    # -------------------------
    # Dataset
    # -------------------------
    # Accuracy/speed balance for RTX 3080 on Windows.
    patch_size = 320
    train_ds = VisDroneCCPatches(
        ROOT,
        train_seqs,
        patch_size=patch_size,
        patches_per_epoch=1600,
        augment=True,
        deterministic=False,
    )
    val_ds = VisDroneCCPatches(
        ROOT,
        val_seqs,
        patch_size=patch_size,
        patches_per_epoch=500,
        augment=False,
        deterministic=True,
    )

    # Slightly smaller batch gives more optimizer updates/epoch for better MAE.
    # If OOM, lower to 20. If still very fast, try 28.
    batch_size = 24 if dev.type == "cuda" else 8 if dev.type == "mps" else 2
    # 4 workers with prefetch 2 = 8 batches queued.  Keeps GPU fed without
    # eating GBs of shared GPU memory like 10 workers * prefetch 4 did.
    # Windows + heavy random-crop loading can stall with many workers,
    # but 2 workers is usually stable and much faster than fully serial loading.
    num_workers = 2 if (is_windows and dev.type != "cpu") else (4 if dev.type != "cpu" else 0)
    pin_memory = dev.type == "cuda"
    # On Windows, persistent workers can occasionally hang between epochs.
    persistent = False

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        prefetch_factor=2 if num_workers > 0 else None,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        prefetch_factor=2 if num_workers > 0 else None,
        drop_last=False,
    )

    # -------------------------
    # Model
    # -------------------------
    model = CSRNetLite()
    model.load_pretrained_frontend()
    model = model.to(dev)

    if use_channels_last:
        model = model.to(memory_format=torch.channels_last)

    if use_compile:
        try:
            model = torch.compile(model)
        except Exception as e:
            print(f"torch.compile failed, continuing without it: {e}")
            use_compile = False

    # Freeze frontend for warmup
    for p in model.frontend.parameters():
        p.requires_grad = False

    # -------------------------
    # Training setup
    # -------------------------
    epochs = 150
    unfreeze_epoch = 5

    criterion = nn.SmoothL1Loss()

    opt = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-4,
        weight_decay=1e-5,
    )
    scheduler = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)

    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    best = float("inf")
    os.makedirs("checkpoints", exist_ok=True)

    # -------------------------
    # Training loop
    # -------------------------
    for epoch in range(1, epochs + 1):
        if epoch == unfreeze_epoch + 1:
            print("\nUnfreezing frontend layers...", flush=True)
            for p in model.frontend.parameters():
                p.requires_grad = True

            opt = torch.optim.Adam(
                [
                    {"params": model.frontend.parameters(), "lr": 1e-5},
                    {"params": model.backend.parameters(), "lr": 1e-4},
                    {"params": model.head.parameters(), "lr": 1e-4},
                ],
                weight_decay=1e-5,
            )
            scheduler = CosineAnnealingLR(
                opt,
                T_max=epochs - unfreeze_epoch,
                eta_min=1e-6,
            )

        model.train()
        running_loss = 0.0
        epoch_start = time.time()
        print(f"Starting epoch {epoch:02d} ({len(train_loader)} batches)...", flush=True)

        num_batches = len(train_loader)
        batch_wait_start = time.time()
        for batch_idx, (imgs, dens) in enumerate(train_loader):
            if batch_idx == 0:
                print(
                    f"  First batch loaded in {time.time() - batch_wait_start:.1f}s",
                    flush=True,
                )
            imgs = imgs.to(dev, non_blocking=True)
            dens = dens.to(dev, non_blocking=True)

            if use_channels_last and dev.type == "cuda":
                imgs = imgs.contiguous(memory_format=torch.channels_last)

            opt.zero_grad(set_to_none=True)

            if use_amp and dev.type == "cuda":
                with torch.amp.autocast("cuda"):
                    pred = model(imgs)
                    loss = criterion(pred, dens)

                scaler.scale(loss).backward()

                if clip_grads:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                scaler.step(opt)
                scaler.update()
            else:
                pred = model(imgs)
                loss = criterion(pred, dens)
                loss.backward()

                if clip_grads:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                opt.step()

            running_loss += loss.item()

            # Print VRAM after first batch so we can verify GPU is being used
            if epoch == 1 and batch_idx == 0:
                print_vram()

            # Heartbeat: show progress during long epochs (especially after unfreeze)
            if ((batch_idx + 1) % log_every_batches == 0) or ((batch_idx + 1) == num_batches):
                elapsed = time.time() - epoch_start
                bps = (batch_idx + 1) / max(elapsed, 1e-6)
                eta = (num_batches - (batch_idx + 1)) / max(bps, 1e-6)
                print(
                    f"  Epoch {epoch:02d} [{batch_idx + 1:>3d}/{num_batches}] "
                    f"loss={loss.item():.5f} | {bps:.2f} it/s | eta={eta:.0f}s",
                    flush=True,
                )

        scheduler.step()

        avg_loss = running_loss / len(train_loader)
        lr = opt.param_groups[0]["lr"]
        epoch_time = time.time() - epoch_start

        # Validate less often to reduce wall-clock time
        if epoch % validate_every == 0 or epoch == 1 or epoch == epochs:
            val_start = time.time()
            val_mae = eval_mae(
                model,
                val_loader,
                dev,
                use_amp=use_amp,
                channels_last=use_channels_last,
            )
            val_time = time.time() - val_start

            print(
                f"Epoch {epoch:02d} | train_loss={avg_loss:.6f} | "
                f"val_MAE(count)={val_mae:.3f} | lr={lr:.2e} | "
                f"train_time={epoch_time:.1f}s | val_time={val_time:.1f}s",
                flush=True,
            )

            if val_mae < best:
                best = val_mae
                torch.save(model.state_dict(), "checkpoints/best_csrnet.pt")
                print("  -> saved checkpoints/best_csrnet.pt")
        else:
            print(
                f"Epoch {epoch:02d} | train_loss={avg_loss:.6f} | "
                f"lr={lr:.2e} | train_time={epoch_time:.1f}s",
                flush=True,
            )

    print(f"\nTraining complete. Best val MAE: {best:.3f}")


if __name__ == "__main__":
    main()