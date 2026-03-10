import os, glob, random
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

# ImageNet stats — must match what VGG-16 was pretrained with
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def color_jitter(img, rng, brightness=0.2, contrast=0.2, saturation=0.15):
    """Random brightness/contrast/saturation shift (operates on 0-1 float RGB)."""
    # Brightness
    if rng.random() < 0.5:
        factor = 1.0 + rng.uniform(-brightness, brightness)
        img = np.clip(img * factor, 0, 1)
    # Contrast
    if rng.random() < 0.5:
        factor = 1.0 + rng.uniform(-contrast, contrast)
        mean = img.mean()
        img = np.clip((img - mean) * factor + mean, 0, 1)
    # Saturation
    if rng.random() < 0.5:
        factor = 1.0 + rng.uniform(-saturation, saturation)
        gray = np.dot(img, [0.2989, 0.5870, 0.1140])[..., None]
        img = np.clip(gray + factor * (img - gray), 0, 1)
    return img.astype(np.float32)


class VisDroneCCPatches(Dataset):
    def __init__(
        self,
        root_dir,
        seqs_file,
        patch_size=384,
        patches_per_epoch=8000,
        augment=True,
        deterministic=False,
    ):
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
            raise RuntimeError("No image/density pairs found.")

        self.patch_size = patch_size
        self.patches_per_epoch = patches_per_epoch
        self.augment = augment
        self.deterministic = deterministic

    def __len__(self):
        # This is “virtual length” so each epoch has a stable number of patches
        return self.patches_per_epoch

    def __getitem__(self, idx):
        if self.deterministic:
            rng = random.Random(idx)
            img_path, den_path = self.items[idx % len(self.items)]
        else:
            rng = random
            img_path, den_path = random.choice(self.items)

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        den = np.load(den_path).astype(np.float32)  # (H/4, W/4) if you used downsample=4

        H, W, _ = img.shape
        ps = self.patch_size

        # density map is downsampled by 4 (since you used downsample=4)
        ds = 4
        denH, denW = den.shape
        assert denH == H // ds and denW == W // ds, "Density size doesn't match image/downsample."

        # choose random crop on the FULL image
        if H <= ps or W <= ps:
            # if frame smaller than patch, center-crop with padding (rare)
            y0 = max(0, (H - ps) // 2)
            x0 = max(0, (W - ps) // 2)
        else:
            y0 = rng.randint(0, H - ps)
            x0 = rng.randint(0, W - ps)

        img_patch = img[y0:y0+ps, x0:x0+ps, :]

        # corresponding crop on density map (scaled coordinates)
        dy0 = y0 // ds
        dx0 = x0 // ds
        dps = ps // ds
        den_patch = den[dy0:dy0+dps, dx0:dx0+dps]

        # basic aug: horizontal flip
        if self.augment and rng.random() < 0.5:
            img_patch = np.ascontiguousarray(img_patch[:, ::-1, :])
            den_patch = np.ascontiguousarray(den_patch[:, ::-1])

        # Color jitter: makes model robust to lighting/shadow variations
        if self.augment:
            img_patch = color_jitter(img_patch, rng)

        # ImageNet normalization (VGG frontend expects this)
        img_patch = (img_patch - IMAGENET_MEAN) / IMAGENET_STD

        img_t = torch.from_numpy(img_patch).permute(2, 0, 1)  # C,H,W
        den_t = torch.from_numpy(den_patch).unsqueeze(0) * 100.0  # 1,h,w  (scaled up so values are learnable)

        return img_t, den_t
