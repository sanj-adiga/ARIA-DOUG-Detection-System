import os
import time
import collections
import math
import cv2
import numpy as np
import torch
from ultralytics import YOLO

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
DETECTION_WEIGHTS = "models/stage1/best-4.pt"
POSE_WEIGHTS      = "yolo11s-pose.pt"          # auto-downloads on first run
VIDEO_SOURCE      = int(os.environ.get("VIDEO_SOURCE", 0))

DET_CONF   = 0.30
DET_IOU    = 0.50
DET_IMGSZ  = 640

POSE_CONF  = 0.25
POSE_IMGSZ = 256   # small crop → small imgsz is fine and fast
POSE_EVERY = 3     # run pose every N frames (CPU-friendly); increase if too slow

DEVICE     = "cuda:0" if torch.cuda.is_available() else "cpu"
HALF       = torch.cuda.is_available()

# ── State-machine thresholds ──
IDLE_VEL_THRESH     = 8.0    # px/frame avg keypoint movement below = idle
IDLE_CONFIRM_FRAMES = 20     # consecutive idle readings before label flips
ACTIVE_CONFIRM_FRAMES = 8

FALL_ASPECT_THRESH  = 1.15   # bbox width/height ratio above = possibly fallen
FALL_HIP_DROP_THRESH= 0.30   # hip-Y / bbox-height drop ratio in one step
FALL_CONFIRM_FRAMES = 4      # consecutive fall readings before FALLEN label
RECOVER_FRAMES      = 30     # frames upright+moving before leaving FALLEN

# ── COCO keypoint indices ──
KP_NOSE        = 0
KP_L_SHOULDER  = 5;  KP_R_SHOULDER = 6
KP_L_HIP       = 11; KP_R_HIP      = 12
KP_L_KNEE      = 13; KP_R_KNEE     = 14
KP_L_ANKLE     = 15; KP_R_ANKLE    = 16
KP_L_WRIST     = 9;  KP_R_WRIST    = 10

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

# ─────────────────────────────────────────────
# Per-track state
# ─────────────────────────────────────────────
class TrackState:
    def __init__(self):
        self.label          = "ACTIVE"       # ACTIVE | IDLE | FALLEN
        self.kp_history     = collections.deque(maxlen=6)  # last N keypoint arrays
        self.idle_counter   = 0
        self.active_counter = 0
        self.fall_counter   = 0
        self.recover_counter= 0
        self.prev_hip_y     = None           # normalised hip-Y (0-1 in bbox)
        self.last_kps       = None           # most recent keypoints (17,3)

    def update(self, kps: np.ndarray, bbox_w: float, bbox_h: float):
        """
        kps: (17, 3) array of (x, y, conf) in ROI-local pixels
        bbox_w/h: detection box dimensions in frame pixels
        """
        self.last_kps = kps

        # ── 1. Keypoint velocity (wrists + ankles) ──
        self.kp_history.append(kps.copy())
        velocity = 0.0
        if len(self.kp_history) >= 2:
            prev = self.kp_history[-2]
            curr = self.kp_history[-1]
            tracked = [KP_L_WRIST, KP_R_WRIST, KP_L_ANKLE, KP_R_ANKLE]
            dists = []
            for idx in tracked:
                if curr[idx, 2] > 0.3 and prev[idx, 2] > 0.3:
                    dx = curr[idx, 0] - prev[idx, 0]
                    dy = curr[idx, 1] - prev[idx, 1]
                    dists.append(math.hypot(dx, dy))
            if dists:
                velocity = sum(dists) / len(dists)

        # ── 2. Fall detection ──
        aspect_ratio = bbox_w / max(bbox_h, 1)

        # Hip midpoint Y relative to bbox height
        hip_y = None
        l_hip, r_hip = kps[KP_L_HIP], kps[KP_R_HIP]
        if l_hip[2] > 0.3 and r_hip[2] > 0.3:
            hip_y = (l_hip[1] + r_hip[1]) / 2.0 / max(bbox_h, 1)

        # Shoulder-to-hip angle (horizontal = fallen)
        angle_horizontal = False
        l_sh, r_sh = kps[KP_L_SHOULDER], kps[KP_R_SHOULDER]
        if (l_sh[2] > 0.3 and r_sh[2] > 0.3 and
                l_hip[2] > 0.3 and r_hip[2] > 0.3):
            sh_mid = np.array([(l_sh[0]+r_sh[0])/2, (l_sh[1]+r_sh[1])/2])
            hi_mid = np.array([(l_hip[0]+r_hip[0])/2, (l_hip[1]+r_hip[1])/2])
            delta  = sh_mid - hi_mid
            angle  = abs(math.degrees(math.atan2(abs(delta[1]), abs(delta[0])+1e-6)))
            angle_horizontal = angle < 35   # torso near horizontal

        hip_dropped = False
        if hip_y is not None and self.prev_hip_y is not None:
            hip_dropped = (hip_y - self.prev_hip_y) > FALL_HIP_DROP_THRESH
        if hip_y is not None:
            self.prev_hip_y = hip_y

        fall_signal = (aspect_ratio > FALL_ASPECT_THRESH) or angle_horizontal or hip_dropped

        # ── 3. State machine ──
        if self.label == "FALLEN":
            if not fall_signal and velocity > IDLE_VEL_THRESH:
                self.recover_counter += 1
                if self.recover_counter >= RECOVER_FRAMES:
                    self.label = "ACTIVE"
                    self.recover_counter = 0
            else:
                self.recover_counter = 0

        else:
            # Fall takes priority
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


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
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


def draw_skeleton(frame, kps_frame, color, conf_thresh=0.3):
    """Draw skeleton on frame. kps_frame in frame-absolute coords."""
    for (a, b) in SKELETON:
        if kps_frame[a, 2] > conf_thresh and kps_frame[b, 2] > conf_thresh:
            pt1 = (int(kps_frame[a, 0]), int(kps_frame[a, 1]))
            pt2 = (int(kps_frame[b, 0]), int(kps_frame[b, 1]))
            cv2.line(frame, pt1, pt2, color, 2)
    for i in range(17):
        if kps_frame[i, 2] > conf_thresh:
            cx, cy = int(kps_frame[i, 0]), int(kps_frame[i, 1])
            cv2.circle(frame, (cx, cy), 4, color, -1)
            cv2.circle(frame, (cx, cy), 4, (255,255,255), 1)


def run_pose_on_crop(pose_model, frame, x1, y1, x2, y2, pad=20):
    """
    Crop person ROI from frame, run pose model, return keypoints
    in frame-absolute coordinates as (17, 3) array, or None.
    """
    h, w = frame.shape[:2]
    cx1 = max(0, x1 - pad)
    cy1 = max(0, y1 - pad)
    cx2 = min(w, x2 + pad)
    cy2 = min(h, y2 + pad)
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None

    results = pose_model.predict(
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

    # Take the highest-confidence detection in the crop
    kp_data = r.keypoints.data.cpu().numpy()   # (N, 17, 3)
    best_idx = np.argmax([kp_data[i, :, 2].mean() for i in range(len(kp_data))])
    kps = kp_data[best_idx]                    # (17, 3) — ROI-local coords

    # Translate back to frame coordinates
    kps_frame = kps.copy()
    kps_frame[:, 0] += cx1
    kps_frame[:, 1] += cy1

    return kps_frame, kps   # frame-abs, roi-local


# ─────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────
def main():
    det_model  = YOLO(DETECTION_WEIGHTS)
    pose_model = YOLO(POSE_WEIGHTS)

    cap = cv2.VideoCapture(VIDEO_SOURCE)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise RuntimeError("Could not open video source")

    track_states: dict[int, TrackState] = {}
    # Cache last known keypoints per track so we can draw between pose frames
    kp_cache: dict[int, np.ndarray] = {}   # frame-abs kps

    frame_idx = 0
    prev_t    = time.time()

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        # ── Stage 1: Detect + Track ──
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
                    continue   # skip untracked detections

                # Init state for new tracks
                if tid not in track_states:
                    track_states[tid] = TrackState()

                state = track_states[tid]

                # ── Stage 2: Pose (every POSE_EVERY frames) ──
                if frame_idx % POSE_EVERY == 0:
                    result = run_pose_on_crop(
                        pose_model, frame, x1, y1, x2, y2
                    )
                    if result is not None:
                        kps_frame, kps_local = result
                        kp_cache[tid] = kps_frame
                        # Update state with ROI-local kps for velocity (stable scale)
                        state.update(kps_local, bbox_w, bbox_h)

                label = state.label
                state_counts[label] += 1
                color = LABEL_COLORS[label]
                t_color = track_color(tid)

                # Draw detection box
                cv2.rectangle(annotated, (x1, y1), (x2, y2), t_color, 2)

                # Draw skeleton from cache
                if tid in kp_cache:
                    draw_skeleton(annotated, kp_cache[tid], color)

                # Label banner above box
                banner = f"ID:{tid}  {label}  {det_c:.2f}"
                (tw, th), _ = cv2.getTextSize(
                    banner, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                by = max(y1 - 5, th + 5)
                cv2.rectangle(annotated,
                              (x1, by - th - 4), (x1 + tw + 4, by + 2),
                              color, -1)
                cv2.putText(annotated, banner,
                            (x1 + 2, by - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)



        # ── HUD ──
        now = time.time()
        fps = 1.0 / max(now - prev_t, 1e-6)
        prev_t = now

        hud_lines = [
            f"People : {people_count}",
            f"Idle   : {state_counts['IDLE']}",
            f"Fallen : {state_counts['FALLEN']}",
        ]

        font_scale = 0.4
        thickness = 1

        for i, line in enumerate(hud_lines):
            y = 22 + i * 18
            cv2.putText(
                annotated,
                line,
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 0, 0),)


        # Purge states for tracks that have disappeared
        if r.boxes is not None and r.boxes.id is not None:
            active_ids = set(r.boxes.id.cpu().numpy().astype(int))
        else:
            active_ids = set()
        for gone_id in list(track_states.keys()):
            if gone_id not in active_ids:
                # Give a grace period — ByteTrack will re-assign same ID
                # if person reappears within track_buffer frames
                pass   # keep state; it won't grow unboundedly due to ByteTrack expiry

        cv2.imshow("Pose Alerts", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
