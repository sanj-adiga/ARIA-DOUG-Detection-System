import os, time
import cv2
import torch
from ultralytics import YOLO


# Config 
WEIGHTS = "models/stage1/best_person_detection.pt"
VIDEO_SOURCE = int(os.environ.get("VIDEO_SOURCE", 0))
CONF = 0.5
IOU = 0.5
IMGSZ = 640 

# Model 
device = 0 if torch.cuda.is_available() else "cpu"
model = YOLO(WEIGHTS)

cap = cv2.VideoCapture(VIDEO_SOURCE)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise RuntimeError("Could not open video source")

prev_t = time.time()

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        continue

    #  DETECT
    results = model.predict(
        source=frame,
        conf=CONF,
        iou=IOU,
        imgsz=IMGSZ,
        device=device,
        half=torch.cuda.is_available(), 
        verbose=False,
    )

    r = results[0]
    annotated = frame.copy()

    people_count = 0

    if r.boxes is not None and len(r.boxes) > 0:
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()

        people_count = len(boxes)

        for (x1, y1, x2, y2), c in zip(boxes, confs):
            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                annotated,
                f"{c:.2f}",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

  

    cv2.putText(
        annotated,
        f"People: {people_count}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2,
    )

    cv2.imshow("Detection", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
