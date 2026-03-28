import os, sys, glob, random
sys.path.append(os.path.dirname(__file__))

import numpy as np
import cv2
import torch

from model_baseline import SmallDensityCNN

ROOT = "/Users/taliamegidish/Desktop/Capstone1/VisDrone2020-CC"
CKPT = "checkpoints/best_baseline.pt"

NUM_SAMPLES = 10   # change this to test more frames

def load_gt_count(seq, frame_id):
    ann_path = os.path.join(ROOT, "annotations", f"{seq}.txt")
    n = 0
    with open(ann_path, "r") as f:
        for line in f:
            parts = [x.strip() for x in line.split(",")]
            if len(parts) < 3:
                continue
            if int(parts[0]) == frame_id:
                n += 1
    return n

def get_all_frames():
    frames = []
    seqs_path = os.path.join(ROOT, "splits", "val_seqs.txt")
    with open(seqs_path, "r") as f:
        seqs = [l.strip() for l in f if l.strip()]

    for seq in seqs:
        imgs = glob.glob(os.path.join(ROOT, "sequences", seq, "*.jpg"))
        for img in imgs:
            frame_id = int(os.path.splitext(os.path.basename(img))[0])
            frames.append((seq, img, frame_id))
    return frames

def run_extra_tests():
    device = torch.device("cpu")

    extra_dir = "outputs/extra_tests"
    out_dir = "outputs/extra_heatmaps"
    os.makedirs(out_dir, exist_ok=True)

    model = SmallDensityCNN().to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device))
    model.eval()

    imgs = glob.glob(os.path.join(extra_dir, "*.jpg")) + \
           glob.glob(os.path.join(extra_dir, "*.png")) + \
           glob.glob(os.path.join(extra_dir, "*.jpeg"))

    if not imgs:
        print(f"No images found in {extra_dir}/")
        return

    for i, img_path in enumerate(sorted(imgs), 1):
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            print(f"Skipping unreadable file: {img_path}")
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0)

        with torch.no_grad():
            pred = model(x).cpu().numpy()[0, 0]
            pred_count = float(pred.sum())

        print(f"[{i:02d}] {os.path.basename(img_path)} | Pred Count={pred_count:.2f}")

        # heatmap
        heat = pred.copy()
        heat = heat / (heat.max() + 1e-8)
        heat = (heat * 255).astype(np.uint8)
        heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)

        base = os.path.splitext(os.path.basename(img_path))[0]
        cv2.imwrite(os.path.join(out_dir, f"{base}_frame.png"), img_bgr)
        cv2.imwrite(os.path.join(out_dir, f"{base}_heat.png"), heat)

    print(f"\nExtra test heatmaps saved to: {out_dir}")

def main():
    device = torch.device("cpu")

    frames = get_all_frames()
    random.shuffle(frames)
    samples = frames[:NUM_SAMPLES]

    model = SmallDensityCNN().to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device))
    model.eval()

    out_dir = "outputs/random_tests"
    os.makedirs(out_dir, exist_ok=True)

    total_err = 0.0

    for i, (seq, img_path, frame_id) in enumerate(samples, 1):
        img_bgr = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = torch.from_numpy(img_rgb).permute(2,0,1).unsqueeze(0)

        with torch.no_grad():
            pred = model(x).cpu().numpy()[0,0]
            pred_count = float(pred.sum())

        gt = load_gt_count(seq, frame_id)
        err = abs(pred_count - gt)
        total_err += err

        print(f"[{i:02d}] Seq {seq} Frame {frame_id:05d} | Pred={pred_count:.2f} | GT={gt} | Err={err:.2f}")

        # heatmap
        heat = pred.copy()
        heat = heat / (heat.max() + 1e-8)
        heat = (heat * 255).astype(np.uint8)
        heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)

        name = f"{i:02d}_seq{seq}_frame{frame_id:05d}"
        cv2.imwrite(os.path.join(out_dir, name + "_frame.png"), img_bgr)
        cv2.imwrite(os.path.join(out_dir, name + "_heat.png"), heat)

    mae = total_err / max(1, len(samples))
    print("\n======================")
    print(f"Tested frames: {len(samples)}")
    print(f"Average MAE: {mae:.3f}")
    print("Saved to:", out_dir)

if __name__ == "__main__":
    print("Select test mode:")
    print("  1) Random frames (VisDrone validation set)")
    print("  2) Extra tests folder (outputs/extra_tests)")
    choice = input("Enter 1 or 2: ").strip()
    if choice == "1":
        main()
    elif choice == "2":
        run_extra_tests()
    else:
        print(f"Invalid choice '{choice}'. Please enter 1 or 2.")
