import os
import sys
import time
import glob
import threading
from dataclasses import dataclass, asdict
from typing import Optional, List, Tuple

import cv2
import numpy as np

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

import torch
import torch.nn as nn

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
HEATMAP_DIR = os.path.join(DATA_DIR, "heatmaps")
SAVED_DIR = os.path.join(DATA_DIR, "saved")
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
CHECKPOINT_PATH = os.environ.get(
    "CSRNET_CKPT",
    os.path.join(PROJECT_ROOT, "checkpoints", "best_csrnet_decent.pt"),
)

MAX_HISTORY = 200
MAX_FRAME_HEIGHT = 540  # downscale to 540p max

os.makedirs(HEATMAP_DIR, exist_ok=True)
os.makedirs(SAVED_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

# --- Clear old frames on startup (no persistence between restarts) ---
for f in glob.glob(os.path.join(HEATMAP_DIR, "*.jpg")):
    try:
        os.remove(f)
    except Exception:
        pass

# -----------------------------
# Model
# -----------------------------
def try_import_model():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from model_csrnet import CSRNetLite  # type: ignore
        return CSRNetLite
    except Exception:
        return None

CSRNetLiteImported = try_import_model()

class CSRNetLiteFallback(nn.Module):
    def __init__(self):
        super().__init__()
        self.frontend = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.backend = nn.Sequential(
            nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        x = self.frontend(x)
        x = self.backend(x)
        x = self.head(x)
        return x

def build_model() -> nn.Module:
    if CSRNetLiteImported is not None:
        return CSRNetLiteImported()
    return CSRNetLiteFallback()

# -----------------------------
# Utilities
# -----------------------------
def now_ms() -> int:
    return int(time.time() * 1000)

# ImageNet stats — must match training (from infer_video.py reference)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_frame(frame_bgr: np.ndarray) -> torch.Tensor:
    """Convert BGR frame to ImageNet-normalized RGB tensor (1, 3, H, W).
    Matches infer_video.py reference exactly."""
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    frame_rgb = (frame_rgb - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).unsqueeze(0)
    return tensor


def create_blue_to_red_colormap(gray: np.ndarray) -> np.ndarray:
    """Custom blue-to-red colormap matching infer_video.py reference."""
    lut = np.zeros((256, 3), dtype=np.uint8)
    for i in range(256):
        ratio = i / 255.0
        lut[i, 0] = int(255 * (1 - ratio))  # Blue
        lut[i, 1] = 0                        # Green
        lut[i, 2] = int(255 * ratio)         # Red
    return lut[gray]


def make_heatmap_overlay(
    density: np.ndarray,
    frame_bgr: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Create heatmap overlay matching infer_video.py reference exactly."""
    h, w = frame_bgr.shape[:2]

    density = np.clip(density, 0, None)

    density_resized = cv2.resize(density, (w, h), interpolation=cv2.INTER_CUBIC)
    density_resized = np.clip(density_resized, 0, None)

    # Large Gaussian blur to spread crowd blobs
    density_resized = cv2.GaussianBlur(density_resized, (61, 61), 0)

    d_max = density_resized.max()
    if d_max > 1e-6:
        norm_f = (density_resized / d_max).astype(np.float32)
    else:
        norm_f = np.zeros((h, w), dtype=np.float32)

    # Gamma < 1 spreads the red blobs wider
    gamma = 0.5
    norm_f = np.power(norm_f, gamma)

    heatmap_gray = (norm_f * 255).astype(np.uint8)

    # Blue-to-red colormap
    heatmap_color = create_blue_to_red_colormap(heatmap_gray).astype(np.float32)

    # Per-pixel alpha blending
    bg_alpha = 0.40
    crowd_alpha = 0.85
    per_pixel_alpha = bg_alpha + norm_f * (crowd_alpha - bg_alpha)
    per_pixel_alpha = np.stack([per_pixel_alpha] * 3, axis=-1)

    frame_f = frame_bgr.astype(np.float32)
    blended = frame_f * (1.0 - per_pixel_alpha) + heatmap_color * per_pixel_alpha

    return np.clip(blended, 0, 255).astype(np.uint8)


def draw_count(frame: np.ndarray, count: float) -> np.ndarray:
    """Draw estimated person count on the frame with background box."""
    text = f"Count: {count:.1f}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 1.0
    thickness = 2
    margin = 10

    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = margin, margin + th + margin

    cv2.rectangle(
        frame,
        (x - margin, y - th - margin),
        (x + tw + margin, y + baseline + margin),
        (0, 0, 0),
        cv2.FILLED,
    )
    cv2.putText(frame, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return frame


def enforce_history_limit(folder: str, keep: int) -> None:
    files = sorted(glob.glob(os.path.join(folder, "*.jpg")))
    if len(files) <= keep:
        return
    to_delete = files[: max(0, len(files) - keep)]
    for f in to_delete:
        try:
            os.remove(f)
        except Exception:
            pass


# -----------------------------
# Shared State
# -----------------------------
@dataclass
class HeatmapRecord:
    id: str
    ts_ms: int
    filename: str
    count_total: float
    source: str
    frame_index: int = 0
    note: Optional[str] = None

class AppState:
    def __init__(self):
        self.lock = threading.Lock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Upload job state
        self.job_id: Optional[str] = None
        self.job_status: str = "idle"  # idle | processing | done | error
        self.job_total_frames: int = 0
        self.job_processed_frames: int = 0
        self.job_error: Optional[str] = None

        # Heatmap records produced by current job
        self.records: List[HeatmapRecord] = []

state = AppState()

# -----------------------------
# Model singleton (loaded once)
# -----------------------------
_model: Optional[nn.Module] = None
_model_lock = threading.Lock()

def get_model() -> nn.Module:
    global _model
    if _model is not None:
        return _model
    with _model_lock:
        if _model is not None:
            return _model
        model = build_model()
        print(f"[CrowdDensity] Model class: {type(model).__name__}")
        ckpt = CHECKPOINT_PATH
        print(f"[CrowdDensity] Checkpoint path: {ckpt}")
        print(f"[CrowdDensity] Checkpoint exists: {os.path.exists(ckpt)}")
        if ckpt and os.path.exists(ckpt):
            sd = torch.load(ckpt, map_location="cpu", weights_only=True)
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            # Strip common prefixes (module., model.)
            cleaned = {}
            for k, v in sd.items():
                nk = k
                for prefix in ("module.", "model."):
                    if nk.startswith(prefix):
                        nk = nk[len(prefix):]
                cleaned[nk] = v
            model.load_state_dict(cleaned, strict=True)
            print(f"[CrowdDensity] Loaded {len(cleaned)} weight tensors from checkpoint")
        else:
            print(f"[CrowdDensity] WARNING: checkpoint not found at {ckpt}")
        model.to(state.device).eval()
        print(f"[CrowdDensity] Model on device: {state.device}")
        _model = model
        return _model


# -----------------------------
# Video processing (background)
# -----------------------------
def process_video_background(video_path: str, job_id: str, skip_frames: int = 0):
    """Process an uploaded video in a background thread."""
    try:
        model = get_model()
        device = state.device

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            with state.lock:
                state.job_status = "error"
                state.job_error = "Cannot open video file"
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        with state.lock:
            state.job_total_frames = total_frames

        frame_idx = 0
        output_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1

            # Process every frame (or skip for speed)
            if (frame_idx - 1) % (skip_frames + 1) != 0:
                continue

            # Downscale to 540p max
            h_orig, w_orig = frame.shape[:2]
            if h_orig > MAX_FRAME_HEIGHT:
                scale = MAX_FRAME_HEIGHT / h_orig
                new_w = int(round(w_orig * scale))
                new_h = int(round(h_orig * scale))
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

            h, w = frame.shape[:2]

            # Pad to multiple of 4 (model output stride)
            pad_h = (4 - h % 4) % 4
            pad_w = (4 - w % 4) % 4
            if pad_h > 0 or pad_w > 0:
                padded = cv2.copyMakeBorder(
                    frame, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101
                )
            else:
                padded = frame

            # Inference with ImageNet normalization
            tensor = preprocess_frame(padded).to(device)
            with torch.no_grad():
                density = model(tensor).cpu().numpy()[0, 0]  # (H/4, W/4)

            # Undo 100x density scale from training
            density = density / 100.0

            # Crop padding from density map
            dh = h // 4
            dw = w // 4
            density = density[:dh, :dw]

            count = float(np.clip(density, 0, None).sum())

            # Create heatmap overlay matching reference implementation
            overlay = make_heatmap_overlay(density, frame, alpha=0.5)
            overlay = draw_count(overlay, count)

            # Save frame
            rec_id = f"{job_id}_{output_idx:06d}"
            filename = f"{rec_id}.jpg"
            out_path = os.path.join(HEATMAP_DIR, filename)
            cv2.imwrite(out_path, overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

            rec = HeatmapRecord(
                id=rec_id,
                ts_ms=int(time.time() * 1000),
                filename=filename,
                count_total=round(count, 2),
                source="upload",
                frame_index=output_idx,
            )

            with state.lock:
                state.records.append(rec)
                state.job_processed_frames = frame_idx

            output_idx += 1

            # Enforce disk limit
            if output_idx % 50 == 0:
                enforce_history_limit(HEATMAP_DIR, MAX_HISTORY)

        cap.release()

        with state.lock:
            state.job_status = "done"
            state.job_processed_frames = total_frames

        print(f"Video processing done: {output_idx} heatmap frames generated")

    except Exception as e:
        import traceback
        traceback.print_exc()
        with state.lock:
            state.job_status = "error"
            state.job_error = str(e)
    finally:
        # Clean up uploaded video file
        try:
            os.remove(video_path)
        except Exception:
            pass


# -----------------------------
# FastAPI App
# -----------------------------
app = FastAPI(title="CSRNet Crowd Density")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    """
    Accept an MP4 upload. Returns immediately.
    Processing happens in background. Poll /api/status for progress.
    """
    if not file.filename or not file.filename.lower().endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Only MP4 files are accepted")

    # Clear previous job data
    with state.lock:
        state.records.clear()
        state.job_status = "processing"
        state.job_total_frames = 0
        state.job_processed_frames = 0
        state.job_error = None
        state.job_id = str(now_ms())
        job_id = state.job_id

    # Clear old heatmap files
    for f in glob.glob(os.path.join(HEATMAP_DIR, "*.jpg")):
        try:
            os.remove(f)
        except Exception:
            pass

    # Save uploaded file to disk
    video_path = os.path.join(UPLOAD_DIR, f"{job_id}.mp4")
    contents = await file.read()
    with open(video_path, "wb") as f_out:
        f_out.write(contents)

    # Start background processing
    t = threading.Thread(
        target=process_video_background,
        args=(video_path, job_id),
        daemon=True,
    )
    t.start()

    return {"ok": True, "job_id": job_id, "message": "Upload received, processing started"}


@app.get("/api/status")
def get_status():
    """Poll this for upload/processing progress."""
    with state.lock:
        return {
            "ok": True,
            "job_id": state.job_id,
            "status": state.job_status,
            "total_frames": state.job_total_frames,
            "processed_frames": state.job_processed_frames,
            "available_heatmaps": len(state.records),
            "error": state.job_error,
        }


@app.get("/api/frames")
def get_frames(offset: int = 0, limit: int = 50):
    """Get heatmap frame records, paginated. Frontend polls this for new frames."""
    with state.lock:
        total = len(state.records)
        items = state.records[offset : offset + limit]
    return {
        "ok": True,
        "total": total,
        "offset": offset,
        "records": [asdict(r) for r in items],
    }


@app.get("/api/image/{image_id}")
def get_image(image_id: str):
    path = os.path.join(HEATMAP_DIR, f"{image_id}.jpg")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/api/state")
def get_state_info():
    with state.lock:
        return {
            "device": str(state.device),
            "checkpoint": CHECKPOINT_PATH,
            "job_id": state.job_id,
            "status": state.job_status,
        }
