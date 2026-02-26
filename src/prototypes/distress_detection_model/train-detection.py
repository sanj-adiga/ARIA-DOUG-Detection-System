import os
import cv2
import torch
from ultralytics import YOLO

# ── Configuration ──
DETECTION_WEIGHTS = "best_person_detection.pt"
VIDEO_SOURCE = int(os.environ.get("VIDEO_SOURCE", 0))  # 0 = default webcam
CONFIDENCE_THRESHOLD = 0.5
TRACKER_TYPE = "bytetrack.yaml"


# ── Load Model ──
device = "cuda" if torch.cuda.is_available() else "cpu"
model = YOLO(DETECTION_WEIGHTS).to(device)

# ── Video Capture ──
cap = cv2.VideoCapture(VIDEO_SOURCE)

if not cap.isOpened():
    raise RuntimeError("Could not open video source")

# ── Main Loop ──
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run detection + tracking
    results = model.track(
        frame,
        conf=CONFIDENCE_THRESHOLD,
        persist=True,
        tracker=TRACKER_TYPE,
        verbose=False,
    )

    annotated_frame = frame.copy()

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()

        for box, track_id, conf in zip(boxes, ids, confs):
            x1, y1, x2, y2 = map(int, box)

            # Draw box
            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            label = f"ID {int(track_id)} | {conf:.2f}"
            cv2.putText(
                annotated_frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

    cv2.imshow("Tracking", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
