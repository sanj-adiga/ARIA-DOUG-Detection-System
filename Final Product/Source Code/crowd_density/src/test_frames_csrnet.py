import os, sys, glob, random
sys.path.append(os.path.dirname(__file__))

import numpy as np
import cv2
import torch

from model_csrnet import CSRNetLite

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "VisDrone2020-CC"))
CKPT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints", "best_csrnet.pt"))

NUM_SAMPLES = 20  # number of random VisDrone frames to test


# ── helpers ──────────────────────────────────────────────────────────────────

def load_model(device):
    model = CSRNetLite().to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device))
    model.eval()
    return model


def to_tensor(img_bgr):
    """BGR uint8 → torch float32 (1,3,H,W) in [0,1], RGB order."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0)


def save_heatmap(pred_den, out_path, target_size=None):
    """
    pred_den   : (h, w) float density map (may be 1/4 input resolution)
    target_size: (W, H) to upsample to — pass the original image size so the
                 heatmap lines up with the frame.
    """
    heat = pred_den.copy()
    heat = heat - heat.min()
    heat = heat / (heat.max() + 1e-8)
    heat = (heat * 255).astype(np.uint8)
    if target_size is not None:
        heat = cv2.resize(heat, target_size, interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    cv2.imwrite(out_path, heat)


def load_gt_count(seq, frame_id):
    ann_path = os.path.join(ROOT, "annotations", f"{seq}.txt")
    n = 0
    with open(ann_path, "r") as f:
        for line in f:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            try:
                if int(parts[0]) == int(frame_id):
                    n += 1
            except ValueError:
                continue
    return n


def pick_frames_from_split(split="val"):
    split_file = os.path.join(ROOT, "splits", "val_seqs.txt" if split == "val" else "train_seqs.txt")
    with open(split_file, "r") as f:
        seqs = [l.strip() for l in f if l.strip()]

    frames = []
    for seq in seqs:
        imgs = sorted(glob.glob(os.path.join(ROOT, "sequences", seq, "*.jpg")))
        for p in imgs:
            try:
                frame_id = int(os.path.splitext(os.path.basename(p))[0])
            except ValueError:
                continue
            frames.append((seq, p, frame_id))
    return frames


# ── mode 1: random VisDrone frames ───────────────────────────────────────────

def run_random_frames():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = load_model(device)

    frames = pick_frames_from_split("val")
    if not frames:
        print("No frames found. Check VisDrone folder structure.")
        return

    random.shuffle(frames)
    samples = frames[:NUM_SAMPLES]

    out_dir = os.path.abspath("outputs/csrnet_random_tests")
    os.makedirs(out_dir, exist_ok=True)

    total_err = 0.0
    for i, (seq, img_path, frame_id) in enumerate(samples, 1):
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            print(f"[{i:02d}] Skipping unreadable image: {img_path}")
            continue

        x = to_tensor(img_bgr).to(device)
        with torch.no_grad():
            pred_den = model(x)[0, 0].cpu().numpy()
            pred_count = float(pred_den.sum()) / 100.0  # undo density scale

        gt = load_gt_count(seq, frame_id)
        err = abs(pred_count - gt)
        total_err += err

        print(f"[{i:02d}] seq={seq} frame={frame_id:05d} | pred={pred_count:.2f} | gt={gt} | err={err:.2f}")

        h, w = img_bgr.shape[:2]
        base = f"{i:02d}_seq{seq}_frame{frame_id:05d}"
        cv2.imwrite(os.path.join(out_dir, base + "_frame.jpg"), img_bgr)
        save_heatmap(pred_den, os.path.join(out_dir, base + "_heat.jpg"), target_size=(w, h))

    mae = total_err / max(1, len(samples))
    print("\n==========================")
    print(f"Tested frames : {len(samples)}")
    print(f"MAE (count)   : {mae:.3f}")
    print(f"Saved to      : {out_dir}")


# ── mode 2: extra_tests folder ───────────────────────────────────────────────

def run_extra_tests():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = load_model(device)

    extra_dir = os.path.abspath("outputs/extra_tests")
    out_dir   = os.path.abspath("outputs/csrnet_extra_heatmaps")
    os.makedirs(out_dir, exist_ok=True)

    imgs = (glob.glob(os.path.join(extra_dir, "*.jpg"))
          + glob.glob(os.path.join(extra_dir, "*.jpeg"))
          + glob.glob(os.path.join(extra_dir, "*.png")))

    if not imgs:
        print(f"No images found in {extra_dir}/")
        return

    for i, img_path in enumerate(sorted(imgs), 1):
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            print(f"[{i:02d}] Skipping unreadable file: {img_path}")
            continue

        x = to_tensor(img_bgr).to(device)
        with torch.no_grad():
            pred_den = model(x)[0, 0].cpu().numpy()
            pred_count = float(pred_den.sum()) / 100.0  # undo density scale

        print(f"[{i:02d}] {os.path.basename(img_path)} | Pred Count={pred_count:.2f}")

        h, w = img_bgr.shape[:2]
        base = os.path.splitext(os.path.basename(img_path))[0]
        cv2.imwrite(os.path.join(out_dir, base + "_frame.jpg"), img_bgr)
        save_heatmap(pred_den, os.path.join(out_dir, base + "_heat.jpg"), target_size=(w, h))

    print(f"\nHeatmaps saved to: {out_dir}")


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Select test mode:")
    print("  1) Random VisDrone validation frames (with GT count comparison)")
    print("  2) Extra tests folder (outputs/extra_tests, no GT)")
    choice = input("Enter 1 or 2: ").strip()

    if choice == "1":
        run_random_frames()
    elif choice == "2":
        run_extra_tests()
    else:
        print(f"Invalid choice '{choice}'. Please enter 1 or 2.")
