import argparse
import time
import threading
from flask import Flask, Response, render_template_string
import cv2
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

# how many clients are connected (so we can idle when nobody watches)
clients = {"raw": 0, "boxes": 0}
clients_lock = threading.Lock()

def inc_client(k: str):
    with clients_lock:
        clients[k] += 1

def dec_client(k: str):
    with clients_lock:
        clients[k] = max(0, clients[k] - 1)

def any_clients():
    with clients_lock:
        return (clients["raw"] + clients["boxes"]) > 0

# -------------------------
# Config defaults (override via CLI)
# -------------------------
YOLO_CONF = 0.12
YOLO_IMGSZ = 960
YOLO_EVERY_N_FRAMES = 5     # run YOLO every N raw frames
MAX_SIDE = 960              # downscale input to this max side
JPEG_QUALITY = 70           # lower = less bandwidth
STREAM_FPS = 30             # cap MJPEG output fps for stability

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE.startswith("cuda"):
    torch.backends.cudnn.benchmark = True

model = None  # loaded in main()


def open_capture(source: str):
    # OpenCV can read RTSP/file/index
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
    else:
        cap = cv2.VideoCapture(source)

    # reduce latency for RTSP if supported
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
        #if no one is watching, just throw away the frames to keep the decoder synced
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


def yolo_loop():
    """Runs YOLO in the background and updates latest_boxes."""
    global latest_boxes, running
    frame_i = 0

    while running:
        # only bother if someone is viewing boxes
        with clients_lock:
            boxes_clients = clients["boxes"]
        if boxes_clients <= 0:
            time.sleep(0.05)
            continue

        with raw_lock:
            frame = None if latest_raw is None else latest_raw.copy()

        if frame is None:
            time.sleep(0.02)
            continue

        frame_i += 1
        if frame_i % max(1, YOLO_EVERY_N_FRAMES) != 0:
            # don't run YOLO every frame
            time.sleep(0.001)
            continue

        try:
            r = model.predict(
                source=frame,
                device=0 if DEVICE.startswith("cuda") else "cpu",
                conf=YOLO_CONF,
                imgsz=YOLO_IMGSZ,
                classes=[0],      # person
                verbose=False,
            )[0]
            annotated = r.plot()
        except Exception as e:
            print("YOLO error:", e)
            annotated = frame

        with boxes_lock:
            latest_boxes = annotated


def get_frame(which: str):
    if which == "raw":
        with raw_lock:
            return None if latest_raw is None else latest_raw.copy()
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
    global YOLO_CONF, YOLO_IMGSZ, YOLO_EVERY_N_FRAMES, MAX_SIDE, JPEG_QUALITY, STREAM_FPS, model

    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="rtsp://10.42.0.1:8554/cam")
    ap.add_argument("--port", type=int, default=8890)

    ap.add_argument("--model", default="yolov8s.pt")
    ap.add_argument("--conf", type=float, default=0.12)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--every", type=int, default=5, help="run YOLO every N frames")
    ap.add_argument("--max_side", type=int, default=960)
    ap.add_argument("--jpeg", type=int, default=70)
    ap.add_argument("--fps", type=int, default=15)
    args = ap.parse_args()

    YOLO_CONF = args.conf
    YOLO_IMGSZ = args.imgsz
    YOLO_EVERY_N_FRAMES = args.every
    MAX_SIDE = args.max_side
    JPEG_QUALITY = args.jpeg
    STREAM_FPS = args.fps

    model = YOLO(args.model)

    # start threads
    threading.Thread(target=capture_loop, args=(args.source,), daemon=True).start()
    threading.Thread(target=yolo_loop, daemon=True).start()

    app.run(host="0.0.0.0", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
