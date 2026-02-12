import os, glob
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

class VisDroneCCDataset(Dataset):
    def __init__(self, root_dir, seqs_file):
        self.root_dir = root_dir
        self.seq_dir = os.path.join(root_dir, "sequences")
        self.den_dir = os.path.join(root_dir, "density_maps")

        with open(seqs_file, "r") as f:
            self.seqs = [l.strip() for l in f if l.strip()]

        self.items = []
        for seq in self.seqs:
            imgs = sorted(glob.glob(os.path.join(self.seq_dir, seq, "*.jpg")))
            for img_path in imgs:
                base = os.path.splitext(os.path.basename(img_path))[0]
                den_path = os.path.join(self.den_dir, seq, base + ".npy")
                if os.path.exists(den_path):
                    self.items.append((img_path, den_path))

        if not self.items:
            raise RuntimeError("No image/density pairs found. Did density_maps generate correctly?")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_path, den_path = self.items[idx]

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1)  # C,H,W

        den = np.load(den_path).astype(np.float32)
        den = torch.from_numpy(den).unsqueeze(0)  # 1,H,W

        return img, den
