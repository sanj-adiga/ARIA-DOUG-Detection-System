import cv2
import sys

print("Probing camera indices...\n")

for i in range(10):
    print(f"Checking camera {i}...", end=" ")
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret and frame is not None:
            h, w = frame.shape[:2]
            print(f"✓ WORKING - Resolution {w}x{h}")
        else:
            print(f"Found but cannot read frames")
        cap.release()
    else:
        print(f"Not available")

print("\nTry the working camera index with:")
print("  python stream_server.py --source <index> --port 8890")
