import os, sys
sys.path.append(os.path.dirname(__file__))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset_visdrone_cc_patches import VisDroneCCPatches
from model_baseline import SmallDensityCNN


ROOT = "/Users/taliamegidish/Desktop/Capstone1/VisDrone2020-CC"

def get_device():
    # CPU-only for your machine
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

    # CPU-friendly settings
    patch_size = 256
    train_ds = VisDroneCCPatches(ROOT, train_seqs, patch_size=patch_size, patches_per_epoch=2000)
    val_ds   = VisDroneCCPatches(ROOT, val_seqs,   patch_size=patch_size, patches_per_epoch=400)

    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=2, shuffle=False, num_workers=0)

    model = SmallDensityCNN().to(dev)
    criterion = nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)

    best = 1e9
    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(1, 21):
        model.train()
        running = 0.0

        for imgs, dens in train_loader:
            imgs = imgs.to(dev)
            dens = dens.to(dev)

            pred = model(imgs)
            loss = criterion(pred, dens)

            opt.zero_grad()
            loss.backward()
            opt.step()

            running += loss.item()

        val_mae = eval_mae(model, val_loader, dev)
        avg_loss = running / len(train_loader)

        print(f"Epoch {epoch:02d} | train_mse={avg_loss:.6f} | val_MAE(count)={val_mae:.3f}")

        if val_mae < best:
            best = val_mae
            torch.save(model.state_dict(), "checkpoints/best_baseline.pt")
            print("  -> saved checkpoints/best_baseline.pt")

if __name__ == "__main__":
    main()
