import os, sys, glob, random, argparse
sys.path.append(os.path.dirname(__file__))

import numpy as np
import cv2
import torch

from model_csrnet import CSRNetLite

def abs_root(default_rel):
    # portable project-root based path: ../VisDrone2020-CC
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", default_rel))

def load_gt_count_points(root, seq, frame_id):
    """
    VisDrone-CC annotation format lines: frame_id,x,y
    Count how many points belong to that frame.
    """
    ann_path = os.path.join(root, "annotations", f"{seq}.txt")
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

def pick_frames_from_split(root, split_file):
    """
    Returns list of (seq, img_path, frame_id)
    Uses your split file containing sequence IDs.
    """
    with open(split_file, "r") as f:
        seqs = [line.strip() for line in f if line.strip()]

    frames = []
    for seq in seqs:
        seq_dir = os.path.join(root, "sequences", seq)
        imgs = sorted(glob.glob(os.path.join(seq_dir, "*.jpg")))
        for p in imgs:
            try:
                frame_id = int(os.path.splitext(os.path.basename(p))[0])
            except ValueError:
                continue
            frames.append((seq, p, frame_id))
    return frames

def to_tensor(img_bgr):
    """
    BGR uint8 -> torch float32 (1,3,H,W) in [0,1], RGB order.
    """
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0)
    return x

def save_heatmap(pred_den, out_path, target_size=None):
    """
    pred_den: (h,w) float map
    Clips negatives to 0 (density can't be negative), normalizes, then
    optionally upsamples to target_size=(W,H) before colorizing.
    """
    heat = np.maximum(pred_den, 0)          # clip negatives
    heat = heat - heat.min()                  # subtract min to maximize contrast
    heat = heat / (heat.max() + 1e-8)       # normalize to [0, 1]
    heat = (heat * 255).astype(np.uint8)
    if target_size is not None:
        heat = cv2.resize(heat, target_size, interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    cv2.imwrite(out_path, heat)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=abs_root("VisDrone2020-CC"),
                    help="Path to VisDrone2020-CC folder")
    ap.add_argument("--ckpt", default=os.path.abspath("checkpoints/best_csrnet.pt"),
                    help="Path to best_csrnet.pt")
    ap.add_argument("--split", default="val", choices=["val", "train"],
                    help="Which split list to sample frames from")
    ap.add_argument("--num", type=int, default=20,
                    help="How many random frames to test")
    ap.add_argument("--out_dir", default=os.path.abspath("outputs/csrnet_tests"),
                    help="Where to save frames + heatmaps")
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    random.seed(args.seed)

    root = args.data_root
    split_file = os.path.join(root, "splits", "val_seqs.txt" if args.split == "val" else "train_seqs.txt")

    if not os.path.exists(root):
        raise FileNotFoundError(f"data_root not found: {root}")
    if not os.path.exists(split_file):
        raise FileNotFoundError(f"split file not found: {split_file}")
    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(f"checkpoint not found: {args.ckpt}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Load model
    model = CSRNetLite().to(device)
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state)
    model.eval()

    frames = pick_frames_from_split(root, split_file)
    if len(frames) == 0:
        raise RuntimeError("No frames found. Check your VisDrone folder structure.")

    random.shuffle(frames)
    frames = frames[:args.num]

    os.makedirs(args.out_dir, exist_ok=True)

    total_abs_err = 0.0

    for i, (seq, img_path, frame_id) in enumerate(frames, 1):
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            print(f"[{i:02d}] Skipping unreadable image:", img_path)
            continue

        x = to_tensor(img_bgr).to(device)

        with torch.no_grad():
            pred = model(x)               # (1,1,h/4,w/4) given your model stride=4
            pred_den = pred[0, 0].detach().cpu().numpy()
            pred_count = float(pred_den.sum()) / 100.0  # undo density scale

        gt_count = load_gt_count_points(root, seq, frame_id)
        err = abs(pred_count - gt_count)
        total_abs_err += err

        print(f"[{i:02d}] seq={seq} frame={frame_id:05d} | pred={pred_count:.2f} | gt={gt_count} | err={err:.2f}")

        h, w = img_bgr.shape[:2]
        base = f"{i:02d}_seq{seq}_frame{frame_id:05d}"
        cv2.imwrite(os.path.join(args.out_dir, base + "_frame.jpg"), img_bgr)
        save_heatmap(pred_den, os.path.join(args.out_dir, base + "_heat.jpg"), target_size=(w, h))

    mae = total_abs_err / max(1, len(frames))
    print("\n==========================")
    print("Test frames:", len(frames))
    print("MAE (count):", round(mae, 3))
    print("Saved outputs to:", args.out_dir)

if __name__ == "__main__":
    main()
