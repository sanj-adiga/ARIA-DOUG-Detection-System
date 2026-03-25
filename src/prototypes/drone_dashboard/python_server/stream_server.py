import argparse
import collections
import glob
import json
import math
import os
import time
import threading
from flask import Flask, Response, render_template_string
import cv2
import numpy as np
import torch
from ultralytics import YOLO

app = Flask(__name__)

# -------------------------
# Shared buffers
# -------------------------
latest_raw = None
latest_boxes = None
raw_lock = threading.Lock()
boxes_lock = threading.Lock()
running = True

# Demo-video buffers (pre-recorded MP4 playback through ML)
latest_demo_raw = None
latest_demo_boxes = None
demo_raw_lock = threading.Lock()
demo_boxes_lock = threading.Lock()

# Latest detection data exposed via /detections
latest_detections = {}
detections_lock = threading.Lock()

# Demo detection data exposed via /demo_detections
latest_demo_detections = {}
demo_detections_lock = threading.Lock()

# how many clients are connected (so we can idle when nobody watches)
clients = {"raw": 0, "boxes": 0, "demo_boxes": 0}
clients_lock = threading.Lock()

# Grace period: keep ML pipelines warm for a few seconds after clients disconnect
# so toggling back is instant instead of waiting for a cold-start frame.
KEEPALIVE_SECS = 5.0
_last_disconnect = {"raw": 0.0, "boxes": 0.0, "demo_boxes": 0.0}

def inc_client(k: str):
    with clients_lock:
        clients[k] += 1

def dec_client(k: str):
    with clients_lock:
        clients[k] = max(0, clients[k] - 1)
        if clients[k] == 0:
            _last_disconnect[k] = time.time()

def any_clients():
    with clients_lock:
        if (clients["raw"] + clients["boxes"]) > 0:
            return True
        # keep alive during grace period
        now = time.time()
        return (now - _last_disconnect["raw"] < KEEPALIVE_SECS or
                now - _last_disconnect["boxes"] < KEEPALIVE_SECS)

def any_boxes_clients():
    """Check if boxes pipeline should be active (clients or grace period)."""
    with clients_lock:
        if clients["boxes"] > 0:
            return True
        return time.time() - _last_disconnect["boxes"] < KEEPALIVE_SECS

def any_demo_clients():
    """Check if demo pipeline should be active (clients or grace period)."""
    with clients_lock:
        if clients["demo_boxes"] > 0:
            return True
        return time.time() - _last_disconnect["demo_boxes"] < KEEPALIVE_SECS

# -------------------------
# Config defaults (override via CLI)
# -------------------------
DET_CONF   = 0.30
DET_IOU    = 0.50
DET_IMGSZ  = 640

POSE_CONF  = 0.25
POSE_IMGSZ = 256
POSE_EVERY = 3          # run pose every N detection frames

MAX_SIDE = 960          # downscale input to this max side
JPEG_QUALITY = 65       # lower = less bandwidth
STREAM_FPS = 15         # cap MJPEG output fps (15 is smooth enough for a dashboard)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE.startswith("cuda"):
    torch.backends.cudnn.benchmark = True
HALF = torch.cuda.is_available()

det_model  = None   # person detector  (loaded in main)
pose_model = None   # pose estimator   (loaded in main)

demo_det_model  = None   # separate instance for demo pipeline
demo_pose_model = None   # separate instance for demo pipeline

# ── State-machine thresholds ──
IDLE_VEL_THRESH         = 8.0
IDLE_CONFIRM_FRAMES     = 20
ACTIVE_CONFIRM_FRAMES   = 8
FALL_CONFIRM_FRAMES     = 2        # Fast detection
RECOVER_FRAMES          = 30

# Top-down distress detection: count visible keypoints
# Lying on back (distress): 10+ keypoints visible
# Standing upright: 2-8 keypoints visible (just head and shoulders)
VISIBLE_KEYPOINT_THRESHOLD = 14    # If >= 10 keypoints visible → FALLEN
KP_CONF_THRESH          = 0.5      # Keypoint confidence threshold

# ── COCO keypoint indices ──
KP_NOSE       = 0
KP_L_SHOULDER = 5;  KP_R_SHOULDER = 6
KP_L_HIP      = 11; KP_R_HIP      = 12
KP_L_KNEE     = 13; KP_R_KNEE     = 14
KP_L_ANKLE    = 15; KP_R_ANKLE    = 16
KP_L_WRIST    = 9;  KP_R_WRIST    = 10

SKELETON = [
    (KP_L_SHOULDER, KP_R_SHOULDER),
    (KP_L_SHOULDER, KP_L_HIP),
    (KP_R_SHOULDER, KP_R_HIP),
    (KP_L_HIP,      KP_R_HIP),
    (KP_L_HIP,      KP_L_KNEE),
    (KP_R_HIP,      KP_R_KNEE),
    (KP_L_KNEE,     KP_L_ANKLE),
    (KP_R_KNEE,     KP_R_ANKLE),
    (KP_L_SHOULDER, KP_L_WRIST),
    (KP_R_SHOULDER, KP_R_WRIST),
]

LABEL_COLORS = {
    "ACTIVE": (0,   220,  50),
    "IDLE":   (0,   200, 255),
    "FALLEN": (0,    30, 255),
}

TRACK_PALETTE = [
    (255,56,56),(255,157,151),(255,112,31),(255,178,29),(207,210,49),
    (72,249,10),(146,204,23),(61,219,134),(26,147,52),(0,212,187),
    (44,153,168),(0,194,255),(52,69,147),(100,115,255),(0,24,236),
    (132,56,255),(82,0,133),(203,56,255),(255,149,200),(255,55,199),
]

def track_color(tid):
    return TRACK_PALETTE[int(tid) % len(TRACK_PALETTE)]


# -------------------------
# Per-track pose state machine
# -------------------------
class TrackState:
    def __init__(self):
        self.label           = "ACTIVE"
        self.kp_history      = collections.deque(maxlen=6)
        self.idle_counter    = 0
        self.active_counter  = 0
        self.fall_counter    = 0
        self.recover_counter = 0
        self.prev_hip_y      = None
        self.last_kps        = None

    def update(self, kps: np.ndarray, bbox_w: float, bbox_h: float):
        self.last_kps = kps
        self.kp_history.append(kps.copy())

        # velocity from wrists + ankles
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

        # Top-down logic: COUNT VISIBLE KEYPOINTS
        # If lying on back: full skeleton visible (10+ keypoints)
        # If standing upright: only head visible (2-3 keypoints)
        visible_keypoints = np.sum(kps[:, 2] > KP_CONF_THRESH)

        # Fall signal: many keypoints visible = lying down
        fall_signal = visible_keypoints >= VISIBLE_KEYPOINT_THRESHOLD

        # state machine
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
                self.idle_counter  = 0
                if self.fall_counter >= FALL_CONFIRM_FRAMES:
                    self.label = "FALLEN"
                    self.fall_counter = 0
            else:
                self.fall_counter = 0
                if velocity < IDLE_VEL_THRESH:
                    self.idle_counter   += 1
                    self.active_counter  = 0
                    if self.idle_counter >= IDLE_CONFIRM_FRAMES:
                        self.label = "IDLE"
                else:
                    self.active_counter += 1
                    self.idle_counter    = 0
                    if self.active_counter >= ACTIVE_CONFIRM_FRAMES:
                        self.label = "ACTIVE"


# -------------------------
# Drawing helpers
# -------------------------
def draw_skeleton(frame, kps_frame, color, conf_thresh=0.3):
    for (a, b) in SKELETON:
        if kps_frame[a, 2] > conf_thresh and kps_frame[b, 2] > conf_thresh:
            pt1 = (int(kps_frame[a, 0]), int(kps_frame[a, 1]))
            pt2 = (int(kps_frame[b, 0]), int(kps_frame[b, 1]))
            cv2.line(frame, pt1, pt2, color, 2)
    for i in range(17):
        if kps_frame[i, 2] > conf_thresh:
            cx, cy = int(kps_frame[i, 0]), int(kps_frame[i, 1])
            cv2.circle(frame, (cx, cy), 4, color, -1)
            cv2.circle(frame, (cx, cy), 4, (255, 255, 255), 1)


def run_pose_on_crop(frame, x1, y1, x2, y2, pad=20, model=None):
    """Return (kps_frame_abs, kps_roi_local) or None."""
    if model is None:
        model = pose_model
    h, w = frame.shape[:2]
    cx1 = max(0, x1 - pad)
    cy1 = max(0, y1 - pad)
    cx2 = min(w, x2 + pad)
    cy2 = min(h, y2 + pad)
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None

    results = model.predict(
        source=crop,
        conf=POSE_CONF,
        imgsz=POSE_IMGSZ,
        device=DEVICE,
        half=HALF,
        verbose=False,
    )
    r = results[0]
    if r.keypoints is None or len(r.keypoints.data) == 0:
        return None

    kp_data = r.keypoints.data.cpu().numpy()   # (N, 17, 3)
    best_idx = np.argmax([kp_data[i, :, 2].mean() for i in range(len(kp_data))])
    kps = kp_data[best_idx]                    # (17, 3) ROI-local

    kps_frame = kps.copy()
    kps_frame[:, 0] += cx1
    kps_frame[:, 1] += cy1
    return kps_frame, kps


# -------------------------
# Capture + processing loops
# -------------------------
def open_capture(source: str):
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
    else:
        cap = cv2.VideoCapture(source)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return cap


def maybe_resize(frame, max_side: int):
    if max_side <= 0:
        return frame
    h, w = frame.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return frame
    s = float(max_side) / float(m)
    return cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def capture_loop(source: str):
    """Continuously read frames from source into latest_raw."""
    global latest_raw, running
    cap = open_capture(source)
    if not cap.isOpened():
        print("ERROR: Cannot open source:", source)
        running = False
        return

    while running:
        ok, frame = cap.read()
        if not ok or frame is None:
            time.sleep(0.02)
            continue

        # If nobody is watching, just throw away frames to keep decoder synced
        if not any_clients():
            continue

        frame = maybe_resize(frame, MAX_SIDE)

        with raw_lock:
            latest_raw = frame

    cap.release()


def pose_loop():
    """
    Full pose-detection pipeline:
      detect + track people → run pose on each crop every POSE_EVERY frames
      → draw skeleton + ACTIVE/IDLE/FALLEN labels → push to latest_boxes
    """
    global latest_boxes, running

    track_states: dict = {}   # tid -> TrackState
    kp_cache:     dict = {}   # tid -> kps_frame_abs (last good keypoints)
    frame_i = 0

    while running:
        if not any_boxes_clients():
            time.sleep(0.05)
            continue

        with raw_lock:
            frame = None if latest_raw is None else latest_raw.copy()

        if frame is None:
            time.sleep(0.02)
            continue

        frame_i += 1

        try:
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
        except Exception as e:
            print("Detection error:", e)
            continue

        annotated = frame.copy()
        r = det_results[0]
        people_count = 0
        state_counts = collections.Counter()

        if r.boxes is not None and len(r.boxes) > 0:
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            ids   = (r.boxes.id.cpu().numpy().astype(int)
                     if r.boxes.id is not None
                     else [None] * len(boxes))
            people_count = len(boxes)

            for (x1, y1, x2, y2), det_c, tid in zip(boxes, confs, ids):
                x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                bbox_w = x2 - x1
                bbox_h = y2 - y1

                if tid is None:
                    continue

                if tid not in track_states:
                    track_states[tid] = TrackState()

                state = track_states[tid]

                # run pose every POSE_EVERY frames
                if frame_i % POSE_EVERY == 0:
                    result = run_pose_on_crop(frame, x1, y1, x2, y2)
                    if result is not None:
                        kps_frame, kps_local = result
                        kp_cache[tid] = kps_frame
                        state.update(kps_local, bbox_w, bbox_h)

                label = state.label
                state_counts[label] += 1
                color   = LABEL_COLORS[label]
                t_color = track_color(tid)

                cv2.rectangle(annotated, (x1, y1), (x2, y2), t_color, 2)

                if tid in kp_cache:
                    draw_skeleton(annotated, kp_cache[tid], color)

                banner = f"ID:{tid}  {label}  {det_c:.2f}"
                (tw, th), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                by = max(y1 - 5, th + 5)
                cv2.rectangle(annotated,
                              (x1, by - th - 4), (x1 + tw + 4, by + 2),
                              color, -1)
                cv2.putText(annotated, banner, (x1 + 2, by - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # HUD overlay
        hud_lines = [
            f"People : {people_count}",
            f"Idle   : {state_counts['IDLE']}",
            f"Fallen : {state_counts['FALLEN']}",
        ]
        for i, line in enumerate(hud_lines):
            cv2.putText(annotated, line, (10, 22 + i * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)

        with boxes_lock:
            latest_boxes = annotated

        # Publish detection data for /detections endpoint
        persons = []
        if r.boxes is not None and len(r.boxes) > 0:
            for (x1, y1, x2, y2), det_c, tid in zip(boxes, confs, ids):
                if tid is None:
                    continue
                st = track_states.get(tid)
                persons.append({
                    "id": int(tid),
                    "label": st.label if st else "ACTIVE",
                    "confidence": round(float(det_c), 3),
                })
        with detections_lock:
            latest_detections.update({
                "persons": persons,
                "counts": dict(state_counts),
                "total": people_count,
                "timestamp": time.time(),
            })


# -------------------------
# Demo-video capture + processing loops
# -------------------------
_DEMO_VIDEOS_DIR = os.environ.get("DEMO_VIDEOS_DIR", "")


def _list_demo_videos() -> list:
    """Return sorted list of .mp4 files in the demo-videos directory."""
    if not _DEMO_VIDEOS_DIR or not os.path.isdir(_DEMO_VIDEOS_DIR):
        return []
    vids = sorted(glob.glob(os.path.join(_DEMO_VIDEOS_DIR, "*.mov")))
    return vids


def demo_capture_loop():
    """Cycle through all .mov files in demo-videos/, looping forever."""
    global latest_demo_raw, running

    while running:
        videos = _list_demo_videos()
        if not videos:
            print("[demo] No .mov files found in", _DEMO_VIDEOS_DIR)
            time.sleep(2.0)
            continue

        for video_path in videos:
            if not running:
                break
            print(f"[demo] Playing: {os.path.basename(video_path)}")
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"[demo] ERROR: Cannot open {video_path}")
                continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            frame_delay = 1.0 / fps

            while running and cap.isOpened():
                # Pause playback when nobody is watching
                with clients_lock:
                    watching = clients["demo_boxes"] > 0
                if not watching:
                    time.sleep(0.1)
                    continue

                ok, frame = cap.read()
                if not ok:
                    break

                frame = maybe_resize(frame, MAX_SIDE)
                with demo_raw_lock:
                    latest_demo_raw = frame

                time.sleep(frame_delay)

            cap.release()


def demo_pose_loop():
    """Run ML on demo video frames (same pipeline as live pose_loop)."""
    global latest_demo_boxes, running

    track_states: dict = {}
    kp_cache: dict = {}
    frame_i = 0

    while running:
        if not any_demo_clients():
            time.sleep(0.05)
            continue

        with demo_raw_lock:
            frame = None if latest_demo_raw is None else latest_demo_raw.copy()

        if frame is None:
            time.sleep(0.02)
            continue

        frame_i += 1

        try:
            det_results = demo_det_model.track(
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
        except Exception as e:
            print("Demo detection error:", e)
            continue

        annotated = frame.copy()
        r = det_results[0]
        people_count = 0
        state_counts = collections.Counter()

        if r.boxes is not None and len(r.boxes) > 0:
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            ids = (r.boxes.id.cpu().numpy().astype(int)
                   if r.boxes.id is not None
                   else [None] * len(boxes))
            people_count = len(boxes)

            for (x1, y1, x2, y2), det_c, tid in zip(boxes, confs, ids):
                x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                bbox_w = x2 - x1
                bbox_h = y2 - y1

                if tid is None:
                    continue

                if tid not in track_states:
                    track_states[tid] = TrackState()

                state = track_states[tid]

                if frame_i % POSE_EVERY == 0:
                    result = run_pose_on_crop(frame, x1, y1, x2, y2, model=demo_pose_model)
                    if result is not None:
                        kps_frame, kps_local = result
                        kp_cache[tid] = kps_frame
                        state.update(kps_local, bbox_w, bbox_h)

                label = state.label
                state_counts[label] += 1
                color = LABEL_COLORS[label]
                t_color = track_color(tid)

                cv2.rectangle(annotated, (x1, y1), (x2, y2), t_color, 2)

                if tid in kp_cache:
                    draw_skeleton(annotated, kp_cache[tid], color)

                banner = f"ID:{tid}  {label}  {det_c:.2f}"
                (tw, th), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                by = max(y1 - 5, th + 5)
                cv2.rectangle(annotated,
                              (x1, by - th - 4), (x1 + tw + 4, by + 2),
                              color, -1)
                cv2.putText(annotated, banner, (x1 + 2, by - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        hud_lines = [
            f"People : {people_count}",
            f"Idle   : {state_counts['IDLE']}",
            f"Fallen : {state_counts['FALLEN']}",
        ]
        for i, line in enumerate(hud_lines):
            cv2.putText(annotated, line, (10, 22 + i * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)

        with demo_boxes_lock:
            latest_demo_boxes = annotated

        persons = []
        if r.boxes is not None and len(r.boxes) > 0:
            for (x1, y1, x2, y2), det_c, tid in zip(boxes, confs, ids):
                if tid is None:
                    continue
                st = track_states.get(tid)
                persons.append({
                    "id": int(tid),
                    "label": st.label if st else "ACTIVE",
                    "confidence": round(float(det_c), 3),
                })
        with demo_detections_lock:
            latest_demo_detections.update({
                "persons": persons,
                "counts": dict(state_counts),
                "total": people_count,
                "timestamp": time.time(),
            })


def get_frame(which: str):
    if which == "raw":
        with raw_lock:
            return None if latest_raw is None else latest_raw.copy()
    elif which == "demo_boxes":
        with demo_boxes_lock:
            return None if latest_demo_boxes is None else latest_demo_boxes.copy()
    elif which == "demo_raw":
        with demo_raw_lock:
            return None if latest_demo_raw is None else latest_demo_raw.copy()
    else:
        with boxes_lock:
            return None if latest_boxes is None else latest_boxes.copy()


def mjpeg_stream(which: str):
    """Fast streaming generator: never runs YOLO; just serves latest cached frames."""
    inc_client(which)
    try:
        min_dt = 1.0 / max(1, STREAM_FPS)
        last_sent = 0.0

        while True:
            now = time.time()
            if now - last_sent < min_dt:
                time.sleep(0.001)
                continue
            last_sent = now

            frame = get_frame(which)

            # if boxes not ready yet, fall back to raw so it doesn't look frozen
            if frame is None and which == "boxes":
                frame = get_frame("raw")
            if frame is None and which == "demo_boxes":
                frame = get_frame("demo_raw")

            if frame is None:
                time.sleep(0.01)
                continue

            ok, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
            if not ok:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
            )
    finally:
        dec_client(which)


# -------------------------
# MJPEG endpoints
# -------------------------
@app.route("/cam")
@app.route("/cam/")
def cam_raw():
    return Response(mjpeg_stream("raw"),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/cam_boxes")
@app.route("/cam_boxes/")
def cam_boxes():
    return Response(mjpeg_stream("boxes"),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/demo_boxes")
@app.route("/demo_boxes/")
def demo_boxes():
    return Response(mjpeg_stream("demo_boxes"),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/snapshot")
@app.route("/snapshot/")
def snapshot():
    """Return a single JPEG frame from the live webcam feed."""
    frame = get_frame("raw")
    if frame is None:
        return Response("No frame available", status=503)
    ok, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        return Response("Encode failed", status=500)
    return Response(jpg.tobytes(), mimetype="image/jpeg")


@app.route("/detections")
@app.route("/detections/")
def detections():
    with detections_lock:
        data = dict(latest_detections)
    resp = Response(
        json.dumps(data),
        mimetype="application/json",
    )
    resp.headers["Access-Control-Allow-Origin"] = "*"
    return resp


@app.route("/demo_detections")
@app.route("/demo_detections/")
def demo_detections():
    with demo_detections_lock:
        data = dict(latest_demo_detections)
    resp = Response(
        json.dumps(data),
        mimetype="application/json",
    )
    resp.headers["Access-Control-Allow-Origin"] = "*"
    return resp


PAGE = """
<!doctype html>
<html>
<head>
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <style>
    html, body { margin:0; padding:0; width:100%; height:100%; background:black; overflow:hidden; }
    img { width:100%; height:100%; object-fit:cover; display:block; }
  </style>
</head>
<body>
  <img src="{{ src }}" />
</body>
</html>
"""

@app.route("/cam_page")
def cam_page():
    return render_template_string(PAGE, src="/cam")

@app.route("/cam_boxes_page")
def cam_boxes_page():
    return render_template_string(PAGE, src="/cam_boxes")


def main():
    global DET_CONF, DET_IOU, DET_IMGSZ, POSE_CONF, POSE_IMGSZ, POSE_EVERY
    global MAX_SIDE, JPEG_QUALITY, STREAM_FPS, det_model, pose_model
    global demo_det_model, demo_pose_model

    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    _DEFAULT_DET = os.path.abspath(os.path.join(_SCRIPT_DIR, "../../distress_detection_model/best-4.pt"))

    ap = argparse.ArgumentParser()
    ap.add_argument("--source",     default="0",
                    help="Video source (default: 0 for webcam, or RTSP URL, or video file path)")
    ap.add_argument("--port",       type=int, default=8890)
    ap.add_argument("--det-model",  default=_DEFAULT_DET,
                    help="Person detection weights (e.g. best-4.pt)")
    ap.add_argument("--pose-model", default="yolo11s-pose.pt",
                    help="Pose estimation weights (e.g. yolo11s-pose.pt)")
    ap.add_argument("--det-conf",   type=float, default=0.30)
    ap.add_argument("--det-iou",    type=float, default=0.50)
    ap.add_argument("--det-imgsz",  type=int,   default=640)
    ap.add_argument("--pose-conf",  type=float, default=0.25)
    ap.add_argument("--pose-imgsz", type=int,   default=256)
    ap.add_argument("--pose-every", type=int,   default=3,
                    help="Run pose every N detection frames (increase on CPU)")
    ap.add_argument("--max_side",   type=int,   default=960)
    ap.add_argument("--jpeg",       type=int,   default=70)
    ap.add_argument("--fps",        type=int,   default=15)
    args = ap.parse_args()

    DET_CONF   = args.det_conf
    DET_IOU    = args.det_iou
    DET_IMGSZ  = args.det_imgsz
    POSE_CONF  = args.pose_conf
    POSE_IMGSZ = args.pose_imgsz
    POSE_EVERY = args.pose_every
    MAX_SIDE   = args.max_side
    JPEG_QUALITY = args.jpeg
    STREAM_FPS   = args.fps

    print(f"Loading detection model : {args.det_model}")
    det_model = YOLO(args.det_model)
    print(f"Loading pose model      : {args.pose_model}")
    pose_model = YOLO(args.pose_model)

    # start threads
    threading.Thread(target=capture_loop, args=(args.source,), daemon=True).start()
    threading.Thread(target=pose_loop, daemon=True).start()

    if _DEMO_VIDEOS_DIR:
        print(f"Demo videos dir         : {_DEMO_VIDEOS_DIR}")
        print(f"Loading demo det model  : {args.det_model}")
        demo_det_model = YOLO(args.det_model)
        print(f"Loading demo pose model : {args.pose_model}")
        demo_pose_model = YOLO(args.pose_model)
        threading.Thread(target=demo_capture_loop, daemon=True).start()
        threading.Thread(target=demo_pose_loop, daemon=True).start()

    app.run(host="0.0.0.0", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
