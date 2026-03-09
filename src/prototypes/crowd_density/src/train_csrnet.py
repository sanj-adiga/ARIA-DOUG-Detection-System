import os, sys
sys.path.append(os.path.dirname(__file__))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset_visdrone_cc_patches import VisDroneCCPatches
from model_csrnet import CSRNetLite

ROOT = "/Users/taliamegidish/Desktop/Capstone1/VisDrone2020-CC"

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

@torch.no_grad()
def eval_mae(model, loader, dev):
    model.eval()
    mae = 0.0
    n = 0
    for imgs, dens in loader:
        imgs = imgs.to(dev)
        dens = dens.to(dev)

        pred = model(imgs)
        pred_cnt = pred.sum(dim=[1,2,3])
        gt_cnt = dens.sum(dim=[1,2,3])

        mae += (pred_cnt - gt_cnt).abs().sum().item()
        n += imgs.size(0)
    return mae / max(1, n)

def main():
    dev = get_device()
    print("Using device:", dev)

    train_seqs = os.path.join(ROOT, "splits", "train_seqs.txt")
    val_seqs   = os.path.join(ROOT, "splits", "val_seqs.txt")

    patch_size = 256
    train_ds = VisDroneCCPatches(ROOT, train_seqs, patch_size=patch_size, patches_per_epoch=1200)
    val_ds   = VisDroneCCPatches(ROOT, val_seqs,   patch_size=patch_size, patches_per_epoch=300)

    batch_size = 8 if dev.type != "cpu" else 2
    num_workers = 4 if dev.type != "cpu" else 0

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = CSRNetLite()
    model.load_pretrained_frontend()
    model = model.to(dev)

    # Freeze frontend for first 5 epochs to let the backend warm up
    for p in model.frontend.parameters():
        p.requires_grad = False

    epochs = 80
    criterion = nn.SmoothL1Loss()
    opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)

    best = 1e9
    os.makedirs("checkpoints", exist_ok=True)

    unfreeze_epoch = 5

    for epoch in range(1, epochs + 1):
        # Unfreeze frontend after warmup
        if epoch == unfreeze_epoch + 1:
            print("Unfreezing frontend layers...")
            for p in model.frontend.parameters():
                p.requires_grad = True
            # Re-create optimizer with lower lr for pretrained frontend
            opt = torch.optim.Adam([
                {"params": model.frontend.parameters(), "lr": 1e-5},
                {"params": model.backend.parameters(),  "lr": 1e-4},
                {"params": model.head.parameters(),     "lr": 1e-4},
            ], weight_decay=1e-5)
            scheduler = CosineAnnealingLR(opt, T_max=epochs - unfreeze_epoch, eta_min=1e-6)

        model.train()
        running = 0.0

        for imgs, dens in train_loader:
            imgs = imgs.to(dev)
            dens = dens.to(dev)

            pred = model(imgs)
            loss = criterion(pred, dens)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            running += loss.item()

        scheduler.step()

        val_mae = eval_mae(model, val_loader, dev)
        avg_loss = running / len(train_loader)
        lr = opt.param_groups[0]["lr"]

        print(f"Epoch {epoch:02d} | train_loss={avg_loss:.6f} | val_MAE(count)={val_mae:.3f} | lr={lr:.2e}")

        if val_mae < best:
            best = val_mae
            torch.save(model.state_dict(), "checkpoints/best_csrnet.pt")
            print("  -> saved checkpoints/best_csrnet.pt")

    print(f"\nTraining complete. Best val MAE: {best:.3f}")

if __name__ == "__main__":
    main()
