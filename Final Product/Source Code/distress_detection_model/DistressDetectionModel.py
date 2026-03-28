from ultralytics import YOLO
import cv2
import numpy as np

model = YOLO("yolo26n-pose.pt")

cv2.namedWindow("Drone Posture Monitor", cv2.WINDOW_NORMAL)
results = model.track(source=1, stream=True, persist=True, tracker="bytetrack.yaml")

for result in results:
    frame = result.plot()
    counts = {"Standing": 0, "Sitting": 0, "Laying Down": 0}

    if result.boxes is not None and result.keypoints is not None:
        boxes = result.boxes.xyxy.cpu().numpy()
        kpts_all = result.keypoints.data.cpu().numpy()

        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box
            w, h = x2 - x1, y2 - y1
            kpts = kpts_all[i]
            
            # POSTURE LOGIC 
            
            # distance from nose (0) to ankle (15/16) -> this is the apparent legnth of a person
            if kpts[0][2] > 0.3 and (kpts[15][2] > 0.3 or kpts[16][2] > 0.3):
                nose = kpts[0][:2]
                ankle = kpts[15][:2] if kpts[15][2] > kpts[16][2] else kpts[16][:2]
                
                # euclidean distance between head and feet
                body_length = np.linalg.norm(nose - ankle)
                
                #if body length > 70% of  box, then Laying Down
                box_diagonal = np.sqrt(w**2 + h**2)
                
                if body_length > (box_diagonal * 0.75):
                    status = "Laying Down"
                elif body_length > (box_diagonal * 0.4):
                    status = "Sitting"
                else:
                    status = "Standing"
            else:
                # worst case: aspect ratio of the box (Standing from top-down is usually square-ish)
                ratio = max(w, h) / (min(w, h) + 1e-6)
                if ratio > 2.5:
                    status = "Laying Down"
                elif ratio > 1.5:
                    status = "Sitting"
                else:
                    status = "Standing"

            counts[status] += 1
            cv2.putText(frame, status, (int(x1), int(y1) - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    #  overall COUNTER 
    cv2.rectangle(frame, (5, 5), (220, 110), (0, 0, 0), -1)
    y_ptr = 30
    for pos, val in counts.items():
        cv2.putText(frame, f"{pos}: {val}", (15, y_ptr), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        y_ptr += 25

    cv2.imshow("Drone Posture Monitor", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()