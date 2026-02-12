import os, sys, glob
sys.path.append(os.path.dirname(__file__))

import numpy as np
import cv2
import torch

from model_baseline import SmallDensityCNN

ROOT = "/Users/taliamegidish/Desktop/Capstone1/VisDrone2020-CC"
CKPT = "checkpoints/best_baseline.pt"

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

def main():
    device = torch.device("cpu")

    # pick a sample frame from a val sequence
    val_seqs = os.path.join(ROOT, "splits", "val_seqs.txt")
    with open(val_seqs, "r") as f:
        seq = f.readline().strip()

    img_paths = sorted(glob.glob(os.path.join(ROOT, "sequences", seq, "*.jpg")))
    img_path = img_paths[0]
    frame_id = int(os.path.splitext(os.path.basename(img_path))[0])

    img_bgr = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = torch.from_numpy(img_rgb).permute(2,0,1).unsqueeze(0)  # 1,3,H,W

    model = SmallDensityCNN().to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device))
    model.eval()

    with torch.no_grad():
        pred = model(x).cpu().numpy()[0,0]  # (H/4, W/4)
        pred_count = float(pred.sum())

    gt = load_gt_count(seq, frame_id)

    print("Sequence:", seq)
    print("Frame:", frame_id)
    print("Pred count:", round(pred_count, 2))
    print("GT count:", gt)

    # make heatmap
    heat = pred.copy()
    heat = heat / (heat.max() + 1e-8)
    heat = (heat * 255).astype(np.uint8)
    heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)

    out_dir = "outputs"
    os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(os.path.join(out_dir, "frame.png"), img_bgr)
    cv2.imwrite(os.path.join(out_dir, "density_heatmap.png"), heat)

    print("Saved:")
    print("  outputs/frame.png")
    print("  outputs/density_heatmap.png")

if __name__ == "__main__":
    main()
