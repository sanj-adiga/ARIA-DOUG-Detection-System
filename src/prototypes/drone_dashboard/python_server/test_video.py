import os
import cv2

# force TCP (important)
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

url = "rtsp://10.42.0.1:8554/cam"

cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)


if not cap.isOpened():
    print("Failed to open stream")
    exit()

print("Stream opened")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame failed")
        break
   

    cv2.imshow("RTSP Test", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()