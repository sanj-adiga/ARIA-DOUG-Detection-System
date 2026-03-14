import os, glob
import numpy as np

ROOT = "/Users/taliamegidish/Desktop/CAPSTONE1/VisDrone2020-CC"

def load_points_for_frame(seq, frame_id):
    ann_path = os.path.join(ROOT, "annotations", f"{seq}.txt")
    pts = []
    with open(ann_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            a,b,c = [x.strip() for x in line.split(",")]
            if int(a) == frame_id:
                pts.append((float(b), float(c)))
    return pts

def main():
    density_root = os.path.join(ROOT, "density_maps")
    seqs = sorted([d for d in os.listdir(density_root) if os.path.isdir(os.path.join(density_root, d))])
    seq = seqs[0]
    npy_files = sorted(glob.glob(os.path.join(density_root, seq, "*.npy")))
    npy = npy_files[0]
    frame_id = int(os.path.splitext(os.path.basename(npy))[0])

    den = np.load(npy)
    pred_count = float(den.sum())
    gt_count = len(load_points_for_frame(seq, frame_id))

    print("Sequence:", seq)
    print("Frame:", frame_id)
    print("GT count (points):", gt_count)
    print("Density sum:", pred_count)

if __name__ == "__main__":
    main()
