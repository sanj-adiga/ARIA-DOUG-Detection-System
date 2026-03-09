import os
import time
import json
import glob
import shutil
import threading
from dataclasses import dataclass, asdict
from typing import Optional, List, Dict, Any, Tuple

import cv2
import numpy as np
from PIL import Image

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

import torch
import torch.nn as nn
from torchvision import transforms

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
HEATMAP_DIR = os.path.join(DATA_DIR, "heatmaps")
SAVED_DIR = os.path.join(DATA_DIR, "saved")
# --------------------------
DEFAULT_UPDATE_SECONDS = 1.0  # smoothness target per your choice (Option 2)
MAX_HISTORY = 200

os.makedirs(HEATMAP_DIR, exist_ok=True)
os.makedirs(SAVED_DIR, exist_ok=True)

# -----------------------------
# Model (CSRNetLite) - imported if available, otherwise fallback
# -----------------------------
def try_import_model():
    """
    Prefer importing your real model definition to avoid drift.
    Assumes model_csrnet.py is in project root (same level as backend/).
    """
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if root not in os.sys.path:
        os.sys.path.insert(0, root)
    try:
        from model_csrnet import CSRNetLite  # type: ignore
        return CSRNetLite
    except Exception:
        return None

CSRNetLiteImported = try_import_model()

class CSRNetLiteFallback(nn.Module):
    """
    CSRNet-lite fallback matching model_csrnet.py exactly.
    """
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

def clamp_roi(roi: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = roi
    x1 = float(max(0.0, min(1.0, x1)))
    y1 = float(max(0.0, min(1.0, y1)))
    x2 = float(max(0.0, min(1.0, x2)))
    y2 = float(max(0.0, min(1.0, y2)))
    # ensure proper ordering
    x1, x2 = (x1, x2) if x1 <= x2 else (x2, x1)
    y1, y2 = (y1, y2) if y1 <= y2 else (y2, y1)
    # avoid zero-area ROI
    if abs(x2 - x1) < 1e-6:
        x2 = min(1.0, x1 + 1e-3)
    if abs(y2 - y1) < 1e-6:
        y2 = min(1.0, y1 + 1e-3)
    return (x1, y1, x2, y2)

def list_image_files(folder: str) -> List[str]:
    exts = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
    files: List[str] = []
    for e in exts:
        files.extend(glob.glob(os.path.join(folder, e)))
    files.sort()
    return files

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

def overlay_heatmap_on_frame(frame_bgr: np.ndarray, density: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """
    frame_bgr: HxWx3 uint8
    density: h x w float32 (model output density map)
    Returns: HxWx3 uint8 overlay (BGR)
    """
    H, W = frame_bgr.shape[:2]

    # Normalize density for visualization
    den = density.copy()
    den = np.maximum(den, 0.0)
    den = den - den.min()  # subtract min to maximize contrast
    den_norm = den
    maxv = float(den_norm.max()) if den_norm.size else 0.0
    if maxv > 1e-8:
        den_norm = den_norm / maxv
    den_u8 = (den_norm * 255.0).astype(np.uint8)

    # Resize heatmap to original frame size
    heat = cv2.resize(den_u8, (W, H), interpolation=cv2.INTER_CUBIC)
    heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)  # BGR

    # Blend
    overlay = cv2.addWeighted(frame_bgr, 1.0 - alpha, heat_color, alpha, 0.0)
    return overlay

def roi_sum_on_density(density: np.ndarray, roi_norm: Tuple[float, float, float, float], out_downsample: int = 4) -> float:
    """
    density is model output at downsample resolution (typically /4).
    roi_norm is normalized in original frame coordinates.
    We map ROI to density coordinates by using normalized fractions directly.
    """
    x1, y1, x2, y2 = clamp_roi(roi_norm)
    h, w = density.shape[:2]
    ix1 = int(round(x1 * w))
    ix2 = int(round(x2 * w))
    iy1 = int(round(y1 * h))
    iy2 = int(round(y2 * h))

    ix1 = max(0, min(w - 1, ix1))
    ix2 = max(0, min(w, ix2))
    iy1 = max(0, min(h - 1, iy1))
    iy2 = max(0, min(h, iy2))

    if ix2 <= ix1:
        ix2 = min(w, ix1 + 1)
    if iy2 <= iy1:
        iy2 = min(h, iy1 + 1)

    return float(density[iy1:iy2, ix1:ix2].sum())

def draw_roi_box(img_bgr: np.ndarray, roi_norm: Tuple[float, float, float, float]) -> None:
    H, W = img_bgr.shape[:2]
    x1, y1, x2, y2 = clamp_roi(roi_norm)
    p1 = (int(x1 * W), int(y1 * H))
    p2 = (int(x2 * W), int(y2 * H))
    cv2.rectangle(img_bgr, p1, p2, (0, 255, 255), 2)  # yellow
    cv2.putText(img_bgr, "ROI", (p1[0], max(20, p1[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

# -----------------------------
# Shared State
# -----------------------------
@dataclass
class HeatmapRecord:
    id: str
    ts_ms: int
    filename: str
    count_total: float
    count_roi: float
    roi: Tuple[float, float, float, float]
    source: str  # "webcam" or "demo"
    note: Optional[str] = None

class AppState:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.last_record: Optional[HeatmapRecord] = None
        self.history: List[HeatmapRecord] = []

        self.roi = (0.1, 0.1, 0.9, 0.9)  # default ROI
        self.source = "webcam"
        self.webcam_index = 0

        self.demo_folder = os.path.abspath(os.path.join(DATA_DIR, "demo_images"))
        os.makedirs(self.demo_folder, exist_ok=True)
        self.demo_files: List[str] = []
        self.demo_idx = 0
        self.demo_interval_seconds = 5.0
        self._demo_last_switch = 0.0

        self.update_seconds = DEFAULT_UPDATE_SECONDS

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.ckpt_path = os.environ.get("CSRNET_CKPT", "").strip()

state = AppState()

# -----------------------------
# Inference Worker
# -----------------------------
class InferenceWorker(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop_event = threading.Event()
        self.model = build_model()
        self.model.eval()

        # load checkpoint if provided
        if state.ckpt_path and os.path.exists(state.ckpt_path):
            sd = torch.load(state.ckpt_path, map_location="cpu")
            # allow either raw state_dict or dict wrapper
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            try:
                self.model.load_state_dict(sd, strict=True)
            except Exception:
                # Some training scripts may have prefixes; try to strip common ones.
                fixed = {}
                for k, v in sd.items():
                    nk = k
                    for prefix in ("module.", "model."):
                        if nk.startswith(prefix):
                            nk = nk[len(prefix):]
                    fixed[nk] = v
                self.model.load_state_dict(fixed, strict=True)

        self.model.to(state.device)

        self.pre = transforms.Compose([
            transforms.ToTensor(),  # converts [0,255] uint8 -> [0,1] float, matching training
        ])

        self.cap: Optional[cv2.VideoCapture] = None

    def get_frame(self) -> Optional[np.ndarray]:
        """
        Returns frame in BGR uint8 (H,W,3)
        """
        with state.lock:
            source = state.source

        if source == "webcam":
            if self.cap is None or not self.cap.isOpened():
                with state.lock:
                    idx = state.webcam_index
                self.cap = cv2.VideoCapture(idx)
                # try to reduce buffering where supported
                try:
                    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass

            ok, frame = self.cap.read()
            if not ok:
                return None
            return frame

        # demo mode: loop images folder every 5 seconds
        with state.lock:
            demo_folder = state.demo_folder
            interval = state.demo_interval_seconds

        if not state.demo_files:
            state.demo_files = list_image_files(demo_folder)
            state.demo_idx = 0
            state._demo_last_switch = 0.0

        if not state.demo_files:
            # no files in demo folder
            return None

        t = time.time()
        if (t - state._demo_last_switch) >= interval:
            state._demo_last_switch = t
            state.demo_idx = (state.demo_idx + 1) % len(state.demo_files)

        path = state.demo_files[state.demo_idx]
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        return img

    @torch.no_grad()
    def infer_density(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Runs model and returns:
          density_map (h,w float32)
          total_count (float)
        """
        # Optional resize to a reasonable max for speed (keeps aspect)
        H, W = frame_bgr.shape[:2]
        max_side = 960
        scale = 1.0
        if max(H, W) > max_side:
            scale = max_side / float(max(H, W))
            new_w = int(round(W * scale))
            new_h = int(round(H * scale))
            frame_bgr = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
            H, W = frame_bgr.shape[:2]

        # Convert BGR->RGB for transforms
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(frame_rgb)

        x = self.pre(pil).unsqueeze(0).to(state.device)
        y = self.model(x)  # 1x1xhxw
        den = y.squeeze(0).squeeze(0).detach().float().cpu().numpy()

        # If frame was resized, density sum must be scaled back to approximate original scale.
        # For visualization + ROI fractions, we operate in normalized coordinates,
        # but count should approximate original frame density:
        # If spatial scale was s (<1), area shrinks by s^2 so sum scales by 1/(s^2).
        if scale != 1.0:
            den = den / (scale * scale)

        total = float(den.sum()) / 100.0  # undo the 100x density scale from training
        return den.astype(np.float32), total

    def save_overlay(self, overlay_bgr: np.ndarray, rec_id: str) -> str:
        filename = f"{rec_id}.jpg"
        out_path = os.path.join(HEATMAP_DIR, filename)
        cv2.imwrite(out_path, overlay_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        return filename

    def run(self):
        with state.lock:
            state.running = True

        last_emit = 0.0

        while not self.stop_event.is_set():
            frame = self.get_frame()
            if frame is None:
                time.sleep(0.05)
                continue

            t = time.time()
            if (t - last_emit) < state.update_seconds:
                # keep reading frames but don’t infer yet (smooth)
                time.sleep(0.01)
                continue
            last_emit = t

            # inference
            den, total = self.infer_density(frame)

            with state.lock:
                roi = state.roi
                source = state.source

            roi_count = roi_sum_on_density(den, roi) / 100.0  # undo 100x density scale

            overlay = overlay_heatmap_on_frame(frame, den, alpha=0.45)
            draw_roi_box(overlay, roi)

            rec_id = f"{now_ms()}"
            filename = self.save_overlay(overlay, rec_id)

            rec = HeatmapRecord(
                id=rec_id,
                ts_ms=int(time.time() * 1000),
                filename=filename,
                count_total=round(total, 2),
                count_roi=round(roi_count, 2),
                roi=roi,
                source=source,
            )

            with state.lock:
                state.last_record = rec
                state.history.insert(0, rec)
                state.history = state.history[:MAX_HISTORY]

            enforce_history_limit(HEATMAP_DIR, MAX_HISTORY)

        with state.lock:
            state.running = False

worker = InferenceWorker()
worker.start()

# -----------------------------
# FastAPI App
# -----------------------------
app = FastAPI(title="CSRNet Heatmap Monitor")

# Local-only, but allow React dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/api/state")
def get_state():
    with state.lock:
        return {
            "running": state.running,
            "device": str(state.device),
            "source": state.source,
            "webcam_index": state.webcam_index,
            "demo_folder": state.demo_folder,
            "demo_interval_seconds": state.demo_interval_seconds,
            "update_seconds": state.update_seconds,
            "roi": state.roi,
            "has_latest": state.last_record is not None,
        }

@app.get("/api/latest")
def get_latest():
    with state.lock:
        rec = state.last_record
    if rec is None:
        return JSONResponse({"ok": False, "message": "No heatmap yet."}, status_code=200)
    return {"ok": True, "record": asdict(rec)}

@app.get("/api/history")
def get_history(limit: int = 200):
    limit = max(1, min(MAX_HISTORY, int(limit)))
    with state.lock:
        items = state.history[:limit]
    return {"ok": True, "records": [asdict(r) for r in items]}

@app.get("/api/image/{image_id}")
def get_image(image_id: str):
    # image_id is rec.id, file is {id}.jpg
    path = os.path.join(HEATMAP_DIR, f"{image_id}.jpg")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(path, media_type="image/jpeg")

@app.get("/api/saved/{image_id}")
def get_saved_image(image_id: str):
    path = os.path.join(SAVED_DIR, f"{image_id}.jpg")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Saved image not found")
    return FileResponse(path, media_type="image/jpeg")

@app.post("/api/save/{image_id}")
def save_image(image_id: str):
    src = os.path.join(HEATMAP_DIR, f"{image_id}.jpg")
    if not os.path.exists(src):
        raise HTTPException(status_code=404, detail="Heatmap not found")
    dst = os.path.join(SAVED_DIR, f"{image_id}.jpg")
    shutil.copy2(src, dst)
    return {"ok": True, "saved_path": dst}

@app.get("/api/roi")
def get_roi():
    with state.lock:
        return {"ok": True, "roi": state.roi}

@app.post("/api/roi")
def set_roi(payload: Dict[str, Any]):
    if "roi" not in payload:
        raise HTTPException(status_code=400, detail="Missing roi")
    roi = payload["roi"]
    if not (isinstance(roi, (list, tuple)) and len(roi) == 4):
        raise HTTPException(status_code=400, detail="roi must be [x1,y1,x2,y2]")
    roi_t = clamp_roi((float(roi[0]), float(roi[1]), float(roi[2]), float(roi[3])))
    with state.lock:
        state.roi = roi_t
    return {"ok": True, "roi": roi_t}

@app.post("/api/source")
def set_source(payload: Dict[str, Any]):
    """
    payload examples:
      {"source":"webcam","webcam_index":0}
      {"source":"demo","demo_folder":"...","demo_interval_seconds":5}
    """
    if "source" not in payload:
        raise HTTPException(status_code=400, detail="Missing source")
    source = payload["source"]
    if source not in ("webcam", "demo"):
        raise HTTPException(status_code=400, detail="source must be 'webcam' or 'demo'")

    with state.lock:
        state.source = source

        if source == "webcam":
            if "webcam_index" in payload:
                state.webcam_index = int(payload["webcam_index"])
        else:
            if "demo_folder" in payload:
                folder_raw = str(payload["demo_folder"]).strip()
                folder_expanded = os.path.expanduser(folder_raw)

                if not os.path.isabs(folder_expanded):
                    folder_expanded = os.path.abspath(os.path.join(PROJECT_ROOT, folder_expanded))
                else:
                    folder_expanded = os.path.abspath(folder_expanded)

                state.demo_folder = folder_expanded
                os.makedirs(state.demo_folder, exist_ok=True)
                return {"ok": True, "state": get_state()}

@app.on_event("shutdown")
def shutdown_event():
    worker.stop_event.set()
    try:
        if worker.cap is not None:
            worker.cap.release()
    except Exception:
        pass