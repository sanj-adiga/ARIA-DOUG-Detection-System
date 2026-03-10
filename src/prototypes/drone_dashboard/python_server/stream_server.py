"""
stream_server.py
────────────────
Low-latency MJPEG relay with pose-based distress detection.

Architecture
────────────
  RTSP (UDP)  ──▶  capture_loop  ──▶  FrameBuffer(raw)  ──────▶  /cam
                        │
                        ▼
                   pose_loop  ──▶  FrameBuffer(boxes)  ──▶  /cam_boxes
                   (PoseDetector)          │
                                           ▼
                                     /detections (JSON)

Latency optimisations
─────────────────────
  • RTSP captured via UDP transport (no TCP retransmission stalls)
  • Each frame JPEG-encoded once, shared as immutable bytes to all clients
  • threading.Condition + generation counter for instant client wake-up
  • ByteTrack persistence maintained across frames via PoseDetector module
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import threading
from flask import Flask, Response, render_template_string, request

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Make the pose_detector_module importable
# ---------------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_MODULE_DIR = os.path.abspath(os.path.join(_SCRIPT_DIR, "../../distress_detection_model"))
if _MODULE_DIR not in sys.path:
    sys.path.insert(0, _MODULE_DIR)

from pose_detector_module import PoseDetector, Config  # type: ignore # noqa: E402

app = Flask(__name__)


# ---------------------------------------------------------------------------
# Thread-safe frame buffer with condition-variable notification
# ---------------------------------------------------------------------------
class FrameBuffer:
    """Pre-encoded JPEG buffer with generation counter for efficient
    multi-client streaming.  Clients call *wait_for_new* which blocks on
    a Condition; the producer calls *publish* which wakes all waiters."""

    __slots__ = ("_jpg", "_cond", "_gen")

    def __init__(self) -> None:
        self._jpg: bytes | None = None
        self._cond = threading.Condition()
        self._gen = 0

    def publish(self, jpg: bytes) -> None:
        with self._cond:
            self._jpg = jpg
            self._gen += 1
            self._cond.notify_all()

    @property
    def latest(self) -> bytes | None:
        with self._cond:
            return self._jpg

    def wait_for_new(self, last_gen: int, timeout: float) -> tuple[bytes | None, int]:
        """Block until a newer frame is available or *timeout* expires."""
        with self._cond:
            if self._gen == last_gen:
                self._cond.wait(timeout=timeout)
            return self._jpg, self._gen


raw_buf   = FrameBuffer()
boxes_buf = FrameBuffer()


# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------
running = True

_latest_detections: dict = {}
_detections_lock = threading.Lock()

_clients = {"raw": 0, "boxes": 0}
_clients_lock = threading.Lock()


def _inc(k: str) -> None:
    with _clients_lock:
        _clients[k] += 1


def _dec(k: str) -> None:
    with _clients_lock:
        _clients[k] = max(0, _clients[k] - 1)


def _any_clients() -> bool:
    with _clients_lock:
        return (_clients["raw"] + _clients["boxes"]) > 0


# ---------------------------------------------------------------------------
# Config (set from CLI in main())
# ---------------------------------------------------------------------------
MAX_SIDE: int     = 960
JPEG_QUALITY: int = 70
STREAM_FPS: int   = 30

detector: PoseDetector | None = None


# ---------------------------------------------------------------------------
# Raw frame hand-off (capture → pose loop)
# ---------------------------------------------------------------------------
_raw_frame: np.ndarray | None = None
_raw_frame_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _resize(frame: np.ndarray, max_side: int) -> np.ndarray:
    if max_side <= 0:
        return frame
    h, w = frame.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return frame
    s = max_side / m
    return cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def _encode(frame: np.ndarray) -> bytes | None:
    ok, buf = cv2.imencode(
        ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    )
    return buf.tobytes() if ok else None


def _open_capture(source: str) -> cv2.VideoCapture:
    if source.isdigit():
        return cv2.VideoCapture(int(source))
    cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return cap


# ---------------------------------------------------------------------------
# Capture loop
# ---------------------------------------------------------------------------
def capture_loop(source: str) -> None:
    """Read frames from the RTSP source, resize, JPEG-encode once, and
    publish to both the raw FrameBuffer and the internal raw-frame slot
    consumed by the pose loop.  Retries on connection failure."""
    global _raw_frame

    while running:
        cap = _open_capture(source)
        if not cap.isOpened():
            print(f"WARN: Cannot open source: {source} — retrying in 5 s …")
            time.sleep(5)
            continue

        print(f"Capture connected: {source}")
        consecutive_fails = 0

        while running:
            ok, frame = cap.read()
            if not ok or frame is None:
                consecutive_fails += 1
                if consecutive_fails > 60:
                    print("Too many consecutive read failures — reconnecting …")
                    break
                time.sleep(0.005)
                continue

            consecutive_fails = 0

            if not _any_clients():
                continue

            frame = _resize(frame, MAX_SIDE)

            with _raw_frame_lock:
                _raw_frame = frame

            jpg = _encode(frame)
            if jpg is not None:
                raw_buf.publish(jpg)

        cap.release()
        if running:
            print("Stream lost, reconnecting in 2 s …")
            time.sleep(2)


# ---------------------------------------------------------------------------
# Pose-detection loop  (delegates all ML work to PoseDetector)
# ---------------------------------------------------------------------------
def pose_loop() -> None:
    """Grab the latest raw frame, run PoseDetector.process_frame (which
    includes ByteTrack + pose estimation), publish the annotated JPEG,
    and update the /detections metadata."""
    global running

    while running:
        with _clients_lock:
            need = _clients["boxes"] > 0
        if not need:
            time.sleep(0.05)
            continue

        with _raw_frame_lock:
            frame = _raw_frame.copy() if _raw_frame is not None else None

        if frame is None:
            time.sleep(0.01)
            continue

        try:
            annotated, det_dict = detector.process_frame(frame)  # type: ignore[union-attr]
        except Exception as e:
            print("Detection error:", e)
            continue

        jpg = _encode(annotated)
        if jpg is not None:
            boxes_buf.publish(jpg)

        persons = []
        state_counts: dict[str, int] = {}
        for tid, info in det_dict.items():
            persons.append({
                "id":         int(tid),
                "label":      info["label"],
                "confidence": round(info["conf"], 3),
            })
            state_counts[info["label"]] = state_counts.get(info["label"], 0) + 1

        with _detections_lock:
            _latest_detections.update({
                "persons":   persons,
                "counts":    state_counts,
                "total":     len(persons),
                "timestamp": time.time(),
            })


# ---------------------------------------------------------------------------
# MJPEG streaming generator
# ---------------------------------------------------------------------------
def _mjpeg_gen(which: str):
    """Yield pre-encoded JPEG multipart chunks.  Wakes via Condition on
    each new frame — no busy-polling."""
    buf      = raw_buf if which == "raw" else boxes_buf
    fallback = raw_buf if which == "boxes" else None
    min_dt   = 1.0 / max(1, STREAM_FPS)

    _inc(which)
    try:
        gen    = 0
        last_t = 0.0
        while True:
            jpg, gen = buf.wait_for_new(gen, timeout=min_dt)

            now = time.time()
            if now - last_t < min_dt:
                continue
            last_t = now

            if jpg is None and fallback is not None:
                jpg = fallback.latest
            if jpg is None:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            )
    finally:
        _dec(which)


# ---------------------------------------------------------------------------
# Flask routes
# ---------------------------------------------------------------------------
@app.after_request
def _cors(resp):
    resp.headers["Access-Control-Allow-Origin"]  = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp


@app.route("/cam")
@app.route("/cam/")
def cam_raw():
    return Response(
        _mjpeg_gen("raw"),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/cam_boxes")
@app.route("/cam_boxes/")
def cam_boxes():
    return Response(
        _mjpeg_gen("boxes"),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/detections")
@app.route("/detections/")
def detections():
    with _detections_lock:
        data = dict(_latest_detections)
    return Response(json.dumps(data), mimetype="application/json")


@app.route("/thresholds", methods=["GET"])
def get_thresholds():
    data = detector.get_state_thresholds() if detector else {}
    return Response(json.dumps(data), mimetype="application/json")


@app.route("/thresholds", methods=["POST", "PUT"])
def set_thresholds():
    body = request.get_json(force=True, silent=True) or {}
    data = detector.update_state_thresholds(body) if detector else {}
    return Response(json.dumps(data), mimetype="application/json")


@app.route("/thresholds/reset", methods=["POST"])
def reset_thresholds():
    data = detector.reset_state_thresholds() if detector else {}
    return Response(json.dumps(data), mimetype="application/json")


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


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main():
    global MAX_SIDE, JPEG_QUALITY, STREAM_FPS, detector

    import torch  # type: ignore[import-unresolved]
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    _DEFAULT_DET = os.path.abspath(
        os.path.join(_SCRIPT_DIR, "../../distress_detection_model/best-4.pt")
    )

    ap = argparse.ArgumentParser(
        description="Low-latency MJPEG relay with pose detection"
    )
    ap.add_argument("--source",         default="rtsp://10.42.0.1:8554/cam")
    ap.add_argument("--port",           type=int,   default=8890)
    ap.add_argument("--det-model",      default=_DEFAULT_DET)
    ap.add_argument("--pose-model",     default="yolo11s-pose.pt")
    ap.add_argument("--det-conf",       type=float, default=0.30)
    ap.add_argument("--det-iou",        type=float, default=0.50)
    ap.add_argument("--det-imgsz",      type=int,   default=640)
    ap.add_argument("--pose-conf",      type=float, default=0.25)
    ap.add_argument("--pose-imgsz",     type=int,   default=256)
    ap.add_argument("--pose-every",     type=int,   default=3)
    ap.add_argument("--max-side",       type=int,   default=960)
    ap.add_argument("--jpeg",           type=int,   default=70)
    ap.add_argument("--fps",            type=int,   default=15)
    ap.add_argument("--rtsp-transport", default="udp", choices=["udp", "tcp"],
                    help="RTP transport for RTSP capture (udp = lower latency)")
    args = ap.parse_args()

    MAX_SIDE     = args.max_side
    JPEG_QUALITY = args.jpeg
    STREAM_FPS   = args.fps

    # Force FFMPEG to use UDP for RTSP RTP transport — eliminates TCP
    # retransmission delays and head-of-line blocking on the capture side.
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
        f"rtsp_transport;{args.rtsp_transport}"
    )

    cfg = Config(
        det_weights  = args.det_model,
        pose_weights = args.pose_model,
        det_conf     = args.det_conf,
        det_iou      = args.det_iou,
        det_imgsz    = args.det_imgsz,
        pose_conf    = args.pose_conf,
        pose_imgsz   = args.pose_imgsz,
        pose_every   = args.pose_every,
    )

    print(f"Device          : {cfg.device}")
    print(f"Det model       : {cfg.det_weights}")
    print(f"Pose model      : {cfg.pose_weights}")
    print(f"RTSP transport  : {args.rtsp_transport}")

    detector = PoseDetector(cfg)

    threading.Thread(target=capture_loop, args=(args.source,), daemon=True).start()
    threading.Thread(target=pose_loop, daemon=True).start()

    app.run(host="0.0.0.0", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
