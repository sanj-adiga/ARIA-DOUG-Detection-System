"""
Person Detection + Pose + State Tracking Server
-------------------------------------------------
- Reads:    rtsp://10.42.0.1:8554/cam
- Runs:     Stage 1 detection (best_person_detection.pt) + ByteTrack
            Stage 2 pose (yolo11s-pose.pt) every POSE_EVERY frames
            State machine: ACTIVE / IDLE / FALLEN per track
- Serves:   http://0.0.0.0:8766/stream  →  MJPEG annotated video (perfect sync)
            ws://0.0.0.0:8765            →  JSON metadata (counts, alerts)

Requirements:
    pip install ultralytics opencv-python-headless websockets torch aiohttp
"""

import asyncio
import collections
import cv2
import json
import logging
import math
import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import websockets
from aiohttp import web
from ultralytics import YOLO

# ── Config ────────────────────────────────────────────────────────────────────
SOURCE_URL = "rtsp://10.42.0.1:8554/cam"
DETECTION_WEIGHTS = "best-4.pt"
POSE_WEIGHTS = "yolo11s-pose.pt"
WS_HOST = "0.0.0.0"
WS_PORT = 8765
INFERENCE_WORKERS = 1  # must be 1 — ByteTrack persist state is not thread-safe

DET_CONF = 0.30
DET_IOU = 0.50
DET_IMGSZ = 480  # was 640 — biggest single speed-up
POSE_CONF = 0.25
POSE_IMGSZ = 192  # was 256 — faster pose with minimal quality loss
POSE_EVERY = 6  # run pose every N frames
STALE_TRACK_FRAMES = 150  # prune tracks not seen for this many frames

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
HALF = torch.cuda.is_available()

# ── MJPEG output ──────────────────────────────────────────────────────────────
MJPEG_PORT = 8766
MAX_OUTPUT_WIDTH = 720
JPEG_QUALITY = 65

# ── State-machine thresholds ──────────────────────────────────────────────────
IDLE_VEL_THRESH = 8.0
IDLE_CONFIRM_FRAMES = 20
ACTIVE_CONFIRM_FRAMES = 8
FALL_ASPECT_THRESH = 1.15
FALL_HIP_DROP_THRESH = 0.30
FALL_CONFIRM_FRAMES = 4
RECOVER_FRAMES = 30

# ── COCO keypoint indices ─────────────────────────────────────────────────────
KP_NOSE = 0
KP_L_SHOULDER = 5
KP_R_SHOULDER = 6
KP_L_HIP = 11
KP_R_HIP = 12
KP_L_KNEE = 13
KP_R_KNEE = 14
KP_L_ANKLE = 15
KP_R_ANKLE = 16
KP_L_WRIST = 9
KP_R_WRIST = 10

SKELETON = [
    (KP_L_SHOULDER, KP_R_SHOULDER),
    (KP_L_SHOULDER, KP_L_HIP),
    (KP_R_SHOULDER, KP_R_HIP),
    (KP_L_HIP, KP_R_HIP),
    (KP_L_HIP, KP_L_KNEE),
    (KP_R_HIP, KP_R_KNEE),
    (KP_L_KNEE, KP_L_ANKLE),
    (KP_R_KNEE, KP_R_ANKLE),
    (KP_L_SHOULDER, KP_L_WRIST),
    (KP_R_SHOULDER, KP_R_WRIST),
]

LABEL_COLORS = {
    "ACTIVE": (0, 220, 50),
    "IDLE": (0, 200, 255),
    "FALLEN": (0, 30, 255),
}

TRACK_PALETTE = [
    (255, 56, 56),
    (255, 157, 151),
    (255, 112, 31),
    (255, 178, 29),
    (207, 210, 49),
    (72, 249, 10),
    (146, 204, 23),
    (61, 219, 134),
    (26, 147, 52),
    (0, 212, 187),
    (44, 153, 168),
    (0, 194, 255),
    (52, 69, 147),
    (100, 115, 255),
    (0, 24, 236),
    (132, 56, 255),
    (82, 0, 133),
    (203, 56, 255),
    (255, 149, 200),
    (255, 55, 199),
]
# ──────────────────────────────────────────────────────────────────────────────

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

CLIENTS: set = set()
executor = ThreadPoolExecutor(max_workers=INFERENCE_WORKERS)

# MJPEG stream state
_latest_jpeg: bytes = b""
_jpeg_condition: asyncio.Condition | None = None  # created in main()
_mjpeg_clients: int = 0


# ── Per-track state ───────────────────────────────────────────────────────────
class TrackState:
    def __init__(self):
        self.label = "ACTIVE"
        self.kp_history = collections.deque(maxlen=6)
        self.idle_counter = 0
        self.active_counter = 0
        self.fall_counter = 0
        self.recover_counter = 0
        self.prev_hip_y = None
        self.last_kps = None

    def update(self, kps: np.ndarray, bbox_w: float, bbox_h: float):
        self.last_kps = kps
        self.kp_history.append(kps.copy())

        velocity = 0.0
        if len(self.kp_history) >= 2:
            prev = self.kp_history[-2]
            curr = self.kp_history[-1]
            dists = []
            for idx in [KP_L_WRIST, KP_R_WRIST, KP_L_ANKLE, KP_R_ANKLE]:
                if curr[idx, 2] > 0.3 and prev[idx, 2] > 0.3:
                    dx = curr[idx, 0] - prev[idx, 0]
                    dy = curr[idx, 1] - prev[idx, 1]
                    dists.append(math.hypot(dx, dy))
            if dists:
                velocity = sum(dists) / len(dists)

        aspect_ratio = bbox_w / max(bbox_h, 1)

        hip_y = None
        l_hip, r_hip = kps[KP_L_HIP], kps[KP_R_HIP]
        if l_hip[2] > 0.3 and r_hip[2] > 0.3:
            hip_y = (l_hip[1] + r_hip[1]) / 2.0 / max(bbox_h, 1)

        angle_horizontal = False
        l_sh, r_sh = kps[KP_L_SHOULDER], kps[KP_R_SHOULDER]
        if l_sh[2] > 0.3 and r_sh[2] > 0.3 and l_hip[2] > 0.3 and r_hip[2] > 0.3:
            sh_mid = np.array([(l_sh[0] + r_sh[0]) / 2, (l_sh[1] + r_sh[1]) / 2])
            hi_mid = np.array([(l_hip[0] + r_hip[0]) / 2, (l_hip[1] + r_hip[1]) / 2])
            delta = sh_mid - hi_mid
            angle = abs(math.degrees(math.atan2(abs(delta[1]), abs(delta[0]) + 1e-6)))
            angle_horizontal = angle < 35

        hip_dropped = False
        if hip_y is not None and self.prev_hip_y is not None:
            hip_dropped = (hip_y - self.prev_hip_y) > FALL_HIP_DROP_THRESH
        if hip_y is not None:
            self.prev_hip_y = hip_y

        fall_signal = (
            (aspect_ratio > FALL_ASPECT_THRESH) or angle_horizontal or hip_dropped
        )

        if self.label == "FALLEN":
            if not fall_signal and velocity > IDLE_VEL_THRESH:
                self.recover_counter += 1
                if self.recover_counter >= RECOVER_FRAMES:
                    self.label = "ACTIVE"
                    self.recover_counter = 0
            else:
                self.recover_counter = 0
        else:
            if fall_signal:
                self.fall_counter += 1
                self.idle_counter = 0
                if self.fall_counter >= FALL_CONFIRM_FRAMES:
                    self.label = "FALLEN"
                    self.fall_counter = 0
            else:
                self.fall_counter = 0
                if velocity < IDLE_VEL_THRESH:
                    self.idle_counter += 1
                    self.active_counter = 0
                    if self.idle_counter >= IDLE_CONFIRM_FRAMES:
                        self.label = "IDLE"
                else:
                    self.active_counter += 1
                    self.idle_counter = 0
                    if self.active_counter >= ACTIVE_CONFIRM_FRAMES:
                        self.label = "ACTIVE"


# ── Helpers ───────────────────────────────────────────────────────────────────
def track_color(tid):
    return TRACK_PALETTE[int(tid) % len(TRACK_PALETTE)]


def draw_skeleton(frame, kps_frame, color, conf_thresh=0.3):
    for a, b in SKELETON:
        if kps_frame[a, 2] > conf_thresh and kps_frame[b, 2] > conf_thresh:
            pt1 = (int(kps_frame[a, 0]), int(kps_frame[a, 1]))
            pt2 = (int(kps_frame[b, 0]), int(kps_frame[b, 1]))
            cv2.line(frame, pt1, pt2, color, 2)
    for i in range(17):
        if kps_frame[i, 2] > conf_thresh:
            cx, cy = int(kps_frame[i, 0]), int(kps_frame[i, 1])
            cv2.circle(frame, (cx, cy), 4, color, -1)
            cv2.circle(frame, (cx, cy), 4, (255, 255, 255), 1)


def batch_pose(pose_model, frame, tracks, pad=20):
    """Run pose model ONCE on all person crops (batched).
    Returns dict  tid -> (kps_frame, kps_local, bbox_w, bbox_h)
    """
    h, w = frame.shape[:2]
    crops, metas = [], []
    for x1, y1, x2, y2, _, tid in tracks:
        cx1 = max(0, x1 - pad)
        cy1 = max(0, y1 - pad)
        cx2 = min(w, x2 + pad)
        cy2 = min(h, y2 + pad)
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            continue
        crops.append(crop)
        metas.append((tid, cx1, cy1, x2 - x1, y2 - y1))

    if not crops:
        return {}

    results = pose_model.predict(
        source=crops,
        conf=POSE_CONF,
        imgsz=POSE_IMGSZ,
        device=DEVICE,
        half=HALF,
        verbose=False,
    )

    out = {}
    for pr, (tid, ox, oy, bw, bh) in zip(results, metas):
        if pr.keypoints is None or len(pr.keypoints.data) == 0:
            continue
        kp_data = pr.keypoints.data.cpu().numpy()
        best_idx = np.argmax([kp_data[i, :, 2].mean() for i in range(len(kp_data))])
        kps = kp_data[best_idx]
        kps_frame = kps.copy()
        kps_frame[:, 0] += ox
        kps_frame[:, 1] += oy
        out[tid] = (kps_frame, kps, bw, bh)
    return out


# ── Models ────────────────────────────────────────────────────────────────────
def load_models():
    log.info(f"Loading models on {DEVICE.upper()}")
    det_model = YOLO(DETECTION_WEIGHTS).to(DEVICE)
    pose_model = YOLO(POSE_WEIGHTS).to(DEVICE)
    log.info("Models loaded")
    return det_model, pose_model


# ── RTSP capture ──────────────────────────────────────────────────────────────
def open_capture(url: str) -> cv2.VideoCapture:
    log.info(f"Connecting to: {url}")
    cap = cv2.VideoCapture(
        f"{url}?rtsp_transport=tcp&fflags=nobuffer&flags=low_delay&max_delay=0&reorder_queue_size=0",
        cv2.CAP_FFMPEG,
    )
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open stream: {url}")
    log.info("Stream opened")
    return cap


class FrameGrabber(threading.Thread):
    """Continuously drains the RTSP buffer, always exposing the latest frame."""

    def __init__(self, url: str):
        super().__init__(daemon=True)
        self.url = url
        self.frame = None
        self.lock = threading.Lock()
        self.alive = True
        self._cap = None

    def run(self):
        while self.alive:
            if self._cap is None or not self._cap.isOpened():
                try:
                    self._cap = open_capture(self.url)
                except Exception as e:
                    log.error(f"Grabber connect failed: {e}. Retrying in 3s...")
                    time.sleep(3)
                    continue
            ret, frame = self._cap.read()
            if not ret:
                log.warning("Grabber lost frame, reconnecting...")
                self._cap.release()
                self._cap = None
                time.sleep(1)
                continue
            with self.lock:
                self.frame = frame

    def latest(self):
        with self.lock:
            return self.frame

    def stop(self):
        self.alive = False
        if self._cap:
            self._cap.release()


# ── Inference (blocking — runs in thread pool) ────────────────────────────────
def run_inference(
    det_model,
    pose_model,
    frame,
    frame_idx: int,
    track_states: dict,
    kp_cache: dict,
) -> tuple:
    """Returns (jpeg_bytes, json_str).
    - jpeg_bytes: JPEG-encoded annotated frame for MJPEG stream (empty if no viewers)
    - json_str:   lightweight JSON metadata for WebSocket clients
    """

    fh, fw = frame.shape[:2]

    det_results = det_model.track(
        source=frame,
        conf=DET_CONF,
        iou=DET_IOU,
        imgsz=DET_IMGSZ,
        device=DEVICE,
        half=HALF,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False,
    )

    r = det_results[0]
    detections = []
    state_counts = collections.Counter()

    # ── Collect valid tracked boxes ───────────────────────────────────────
    valid_tracks = []
    if r.boxes is not None and len(r.boxes) > 0:
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        ids = (
            r.boxes.id.cpu().numpy().astype(int)
            if r.boxes.id is not None
            else [None] * len(boxes)
        )
        for (x1, y1, x2, y2), det_c, tid in zip(boxes, confs, ids):
            if tid is None:
                continue
            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
            if tid not in track_states:
                track_states[tid] = TrackState()
            track_states[tid]._last_seen = frame_idx
            valid_tracks.append((x1, y1, x2, y2, det_c, tid))

    # ── Batched pose inference (single model call for ALL crops) ──────────
    active_tids = {t[5] for t in valid_tracks}
    if frame_idx % POSE_EVERY == 0 and valid_tracks:
        pose_map = batch_pose(pose_model, frame, valid_tracks)
        for tid, (kps_frame, kps_local, bw, bh) in pose_map.items():
            kp_cache[tid] = kps_frame
            track_states[tid].update(kps_local, bw, bh)

    # ── Prune stale tracks & kp_cache ─────────────────────────────────────
    stale = [
        k
        for k, v in track_states.items()
        if getattr(v, "_last_seen", 0) + STALE_TRACK_FRAMES < frame_idx
        and k not in active_tids
    ]
    for k in stale:
        del track_states[k]
        kp_cache.pop(k, None)

    # ── Build JSON metadata + draw annotations ───────────────────────
    need_mjpeg = _mjpeg_clients > 0

    for x1, y1, x2, y2, det_c, tid in valid_tracks:
        state = track_states[tid]
        label = state.label
        state_counts[label] += 1

        detections.append({"id": int(tid), "label": label})

        # ── Draw on frame (only when MJPEG viewers are connected) ─────
        if need_mjpeg:
            color = track_color(tid)
            # Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            # Label tag
            tag = f"#{tid} {label}"
            (tw, th), bl = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(
                frame,
                (x1, y1 - th - bl - 6),
                (x1 + tw + 6, y1),
                color,
                -1,
            )
            cv2.putText(
                frame,
                tag,
                (x1 + 3, y1 - bl - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )
            # Skeleton overlay
            if tid in kp_cache:
                draw_skeleton(frame, kp_cache[tid], color)

    # ── JPEG encode (only when MJPEG viewers are connected) ───────────
    jpeg_bytes = b""
    if need_mjpeg:
        # HUD text
        hud_y = 30
        for lbl in ("ACTIVE", "IDLE", "FALLEN"):
            cnt = state_counts.get(lbl, 0)
            if cnt > 0:
                cv2.putText(
                    frame,
                    f"{lbl}: {cnt}",
                    (10, hud_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    LABEL_COLORS[lbl],
                    2,
                )
                hud_y += 28
        cv2.putText(
            frame,
            f"Total: {len(valid_tracks)}",
            (10, hud_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        # Downscale
        oh, ow = frame.shape[:2]
        if ow > MAX_OUTPUT_WIDTH:
            scale = MAX_OUTPUT_WIDTH / ow
            frame = cv2.resize(
                frame,
                (MAX_OUTPUT_WIDTH, int(oh * scale)),
                interpolation=cv2.INTER_LINEAR,
            )
        _, jpeg_buf = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
        )
        jpeg_bytes = jpeg_buf.tobytes()

    # ── Lightweight JSON payload ──────────────────────────────────────
    payload = json.dumps(
        {
            "count": len(detections),
            "detections": detections,
            "state_counts": dict(state_counts),
            "timestamp": round(time.time(), 3),
        }
    )
    return jpeg_bytes, payload


# ── WebSocket broadcast ───────────────────────────────────────────────────────
_broadcast_task: asyncio.Task | None = None


async def _do_broadcast(payload: str):
    """Send JSON text payload to every client; drop broken ones."""
    if not CLIENTS:
        return
    results = await asyncio.gather(
        *[c.send(payload) for c in list(CLIENTS)],
        return_exceptions=True,
    )
    for client, result in zip(list(CLIENTS), results):
        if isinstance(result, Exception):
            CLIENTS.discard(client)


def schedule_broadcast(payload: str):
    """Fire-and-forget: schedule broadcast without blocking the inference loop.
    If the previous broadcast hasn't finished, skip this frame to avoid backlog."""
    global _broadcast_task
    if _broadcast_task is not None and not _broadcast_task.done():
        return  # previous send still in flight → drop frame to keep latency low
    _broadcast_task = asyncio.get_event_loop().create_task(_do_broadcast(payload))


# ── MJPEG HTTP stream ─────────────────────────────────────────────────────────
async def update_mjpeg(jpeg: bytes):
    """Push new annotated frame to all connected MJPEG viewers."""
    global _latest_jpeg
    async with _jpeg_condition:
        _latest_jpeg = jpeg
        _jpeg_condition.notify_all()


async def mjpeg_handler(request):
    """Serve an infinite MJPEG stream (multipart/x-mixed-replace)."""
    global _mjpeg_clients
    _mjpeg_clients += 1
    log.info(f"MJPEG client connected ({_mjpeg_clients} total)")

    response = web.StreamResponse()
    response.content_type = "multipart/x-mixed-replace; boundary=frame"
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Access-Control-Allow-Origin"] = "*"
    await response.prepare(request)

    try:
        while True:
            async with _jpeg_condition:
                await _jpeg_condition.wait()
                jpeg = _latest_jpeg
            if not jpeg:
                continue
            await response.write(
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: "
                + str(len(jpeg)).encode()
                + b"\r\n\r\n"
                + jpeg
                + b"\r\n"
            )
    except (ConnectionResetError, ConnectionAbortedError, asyncio.CancelledError):
        pass
    except Exception as e:
        log.debug(f"MJPEG client error: {e}")
    finally:
        _mjpeg_clients -= 1
        log.info(f"MJPEG client disconnected ({_mjpeg_clients} remaining)")

    return response


# ── Main detection loop ───────────────────────────────────────────────────────
async def detection_loop(det_model, pose_model, grabber: FrameGrabber):
    loop = asyncio.get_running_loop()
    frame_idx = 0
    track_states = {}
    kp_cache = {}
    fps_count = 0
    fps_timer = time.monotonic()

    while True:
        frame = grabber.latest()
        if frame is None or (not CLIENTS and _mjpeg_clients == 0):
            await asyncio.sleep(0.02)
            continue

        try:
            jpeg_bytes, payload = await loop.run_in_executor(
                executor,
                run_inference,
                det_model,
                pose_model,
                frame,
                frame_idx,
                track_states,
                kp_cache,
            )
            frame_idx += 1

            # Push annotated frame to MJPEG viewers
            if _mjpeg_clients > 0 and jpeg_bytes:
                await update_mjpeg(jpeg_bytes)

            # Push JSON metadata to WebSocket clients
            if CLIENTS:
                schedule_broadcast(payload)

            fps_count += 1
            if time.monotonic() - fps_timer >= 5.0:
                log.info(f"Broadcast FPS: {fps_count / 5:.1f}")
                fps_count = 0
                fps_timer = time.monotonic()

        except Exception as e:
            log.error(f"Inference error: {e}")


# ── WebSocket handler ─────────────────────────────────────────────────────────
async def ws_handler(websocket, path=None):
    log.info(f"Client connected: {websocket.remote_address}")
    CLIENTS.add(websocket)
    try:
        await websocket.send(json.dumps({"status": "connected"}))
        await websocket.wait_closed()
    finally:
        CLIENTS.discard(websocket)
        log.info(f"Client disconnected: {websocket.remote_address}")


async def main():
    global _jpeg_condition
    _jpeg_condition = asyncio.Condition()

    det_model, pose_model = load_models()
    grabber = FrameGrabber(SOURCE_URL)
    grabber.start()

    # ── Start MJPEG HTTP server ───────────────────────────────────────
    app = web.Application()
    app.router.add_get("/stream", mjpeg_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, WS_HOST, MJPEG_PORT)
    await site.start()
    log.info(f"MJPEG stream on http://{WS_HOST}:{MJPEG_PORT}/stream")

    # ── Start WebSocket server ────────────────────────────────────────
    log.info(f"WebSocket server on ws://{WS_HOST}:{WS_PORT}")
    async with websockets.serve(
        ws_handler,
        WS_HOST,
        WS_PORT,
        compression=None,
    ):
        await detection_loop(det_model, pose_model, grabber)


if __name__ == "__main__":
    asyncio.run(main())
