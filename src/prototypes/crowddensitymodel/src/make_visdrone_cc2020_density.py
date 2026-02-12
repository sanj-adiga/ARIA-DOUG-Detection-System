import os
import glob
import numpy as np
import cv2

def gaussian_kernel2d(sigma: float, truncate: float = 4.0):
    radius = int(truncate * sigma + 0.5)
    size = 2 * radius + 1
    ax = np.arange(-radius, radius + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    kernel /= kernel.sum()  # sum=1 so each head contributes 1 count
    return kernel, radius

def add_gaussian(density, x, y, kernel, radius):
    h, w = density.shape
    x = int(round(x))
    y = int(round(y))

    x1 = max(0, x - radius)
    y1 = max(0, y - radius)
    x2 = min(w, x + radius + 1)
    y2 = min(h, y + radius + 1)

    kx1 = x1 - (x - radius)
    ky1 = y1 - (y - radius)
    kx2 = kx1 + (x2 - x1)
    ky2 = ky1 + (y2 - y1)

    if x1 >= x2 or y1 >= y2:
        return

    density[y1:y2, x1:x2] += kernel[ky1:ky2, kx1:kx2]

def read_trainlist(trainlist_path):
    seqs = []
    with open(trainlist_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            # trainlist entries are usually like "00005" or "00005\n"
            seqs.append(s)
    return seqs

def read_sequence_annotations(seq_ann_path):
    """
    VisDrone-CC2020 format (what you pasted):
    frame_id,x,y   comma-separated
    returns dict: frame_id(int) -> list of (x,y)
    """
    frame_to_pts = {}
    with open(seq_ann_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            try:
                frame_id = int(parts[0])
                x = float(parts[1])
                y = float(parts[2])
            except:
                continue
            frame_to_pts.setdefault(frame_id, []).append((x, y))
    return frame_to_pts

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def main(root_dir, out_dir, sigma=4.0, downsample=1):
    annotations_dir = os.path.join(root_dir, "annotations")
    sequences_dir = os.path.join(root_dir, "sequences")
    trainlist_path = os.path.join(root_dir, "trainlist.txt")

    if not os.path.exists(trainlist_path):
        raise RuntimeError(f"Missing trainlist.txt at {trainlist_path}")

    seq_ids = read_trainlist(trainlist_path)
    kernel, radius = gaussian_kernel2d(sigma)

    ensure_dir(out_dir)

    total_frames = 0
    total_points = 0

    for seq in seq_ids:
        seq = seq.strip()
        ann_path = os.path.join(annotations_dir, f"{seq}.txt")
        seq_img_dir = os.path.join(sequences_dir, seq)

        if not os.path.exists(ann_path):
            print(f"[skip] Missing annotation file: {ann_path}")
            continue
        if not os.path.isdir(seq_img_dir):
            print(f"[skip] Missing sequence folder: {seq_img_dir}")
            continue

        frame_to_pts = read_sequence_annotations(ann_path)

        img_paths = sorted(glob.glob(os.path.join(seq_img_dir, "*.jpg")))
        if not img_paths:
            print(f"[skip] No jpgs in {seq_img_dir}")
            continue

        seq_out_dir = os.path.join(out_dir, seq)
        ensure_dir(seq_out_dir)

        for img_path in img_paths:
            base = os.path.splitext(os.path.basename(img_path))[0]  # "00001"
            try:
                frame_id = int(base)
            except:
                continue

            img = cv2.imread(img_path)
            if img is None:
                print(f"[skip] Cannot read {img_path}")
                continue

            h, w = img.shape[:2]
            density = np.zeros((h, w), dtype=np.float32)

            pts = frame_to_pts.get(frame_id, [])
            for (x, y) in pts:
                if 0 <= x < w and 0 <= y < h:
                    add_gaussian(density, x, y, kernel, radius)

            if downsample > 1:
                dh, dw = h // downsample, w // downsample
                density_small = cv2.resize(density, (dw, dh), interpolation=cv2.INTER_AREA)
                density_small *= (downsample * downsample)  # keep sum consistent
                density = density_small

            np.save(os.path.join(seq_out_dir, f"{base}.npy"), density)

            total_frames += 1
            total_points += len(pts)

        print(f"[ok] seq {seq}: frames {len(img_paths)}, points {sum(len(v) for v in frame_to_pts.values())}")

    print(f"[done] wrote density maps to {out_dir}")
    print(f"[stats] frames processed: {total_frames}, total points used: {total_points}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root_dir", required=True, help="Folder containing annotations, sequences, trainlist.txt")
    ap.add_argument("--out_dir", required=True, help="Where to write density_maps/<seq>/<frame>.npy")
    ap.add_argument("--sigma", type=float, default=4.0)
    ap.add_argument("--downsample", type=int, default=1)
    args = ap.parse_args()

    main(args.root_dir, args.out_dir, sigma=args.sigma, downsample=args.downsample)
