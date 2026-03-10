"""
pose_detector.py
────────────────
Self-contained module for person detection, pose estimation, and
activity-state classification.  Import this from both pose_detection.py
(local webcam) and stream_server.py (MJPEG relay) so all shared logic
lives in exactly one place.

Public API
──────────
    from pose_detector import PoseDetector, Config

    cfg = Config(det_weights="models/best.pt", pose_weights="yolo11s-pose.pt")
    detector = PoseDetector(cfg)

    # Per-frame call – returns (annotated_frame, detections_dict)
    annotated, detections = detector.process_frame(frame)

    detections schema:
        {
            <track_id>: {
                "label": "ACTIVE" | "IDLE" | "FALLEN",
                "conf":  float,
                "bbox":  [x1, y1, x2, y2],
            },
            ...
        }
"""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO


# ─────────────────────────────────────────────────────────────────────────────
# Configuration dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Config:
    # Model paths
    det_weights: str  = "best-4.pt"
    pose_weights: str = "yolo11s-pose.pt"

    # Detection
    det_conf:  float = 0.30
    det_iou:   float = 0.50
    det_imgsz: int   = 640

    # Pose
    pose_conf:  float = 0.25
    pose_imgsz: int   = 256
    pose_every: int   = 3       # run pose every N frames (CPU-friendly)
    pose_pad:   int   = 20      # pixel padding around detected bbox for crop

    # Device
    device: str  = field(default_factory=lambda: "cuda:0" if torch.cuda.is_available() else "cpu")
    half:   bool = field(default_factory=torch.cuda.is_available)

    # State-machine thresholds
    idle_vel_thresh:      float = 8.0
    idle_confirm_frames:  int   = 20
    active_confirm_frames: int  = 8
    fall_aspect_thresh:   float = 1.15
    fall_hip_drop_thresh: float = 0.30
    fall_confirm_frames:  int   = 4
    recover_frames:       int   = 30


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

# COCO keypoint indices
KP_NOSE        = 0
KP_L_SHOULDER  = 5;  KP_R_SHOULDER = 6
KP_L_HIP       = 11; KP_R_HIP      = 12
KP_L_KNEE      = 13; KP_R_KNEE     = 14
KP_L_ANKLE     = 15; KP_R_ANKLE    = 16
KP_L_WRIST     = 9;  KP_R_WRIST    = 10

SKELETON: list[tuple[int, int]] = [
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

LABEL_COLORS: dict[str, tuple[int, int, int]] = {
    "ACTIVE": (0,  220,  50),
    "IDLE":   (0,  200, 255),
    "FALLEN": (0,   30, 255),
}

TRACK_PALETTE: list[tuple[int, int, int]] = [
    (255, 56,  56), (255,157,151), (255,112, 31), (255,178, 29), (207,210, 49),
    ( 72,249,  10), (146,204, 23), ( 61,219,134), ( 26,147, 52), (  0,212,187),
    ( 44,153, 168), (  0,194,255), ( 52, 69,147), (100,115,255), (  0, 24,236),
    (132, 56, 255), ( 82,  0,133), (203, 56,255), (255,149,200), (255, 55,199),
]


def track_color(tid: int) -> tuple[int, int, int]:
    return TRACK_PALETTE[int(tid) % len(TRACK_PALETTE)]


# ─────────────────────────────────────────────────────────────────────────────
# Per-track state
# ─────────────────────────────────────────────────────────────────────────────

class TrackState:
    """Holds per-person history and runs the ACTIVE / IDLE / FALLEN state machine."""

    def __init__(self, cfg: Config) -> None:
        self._cfg            = cfg
        self.label           = "ACTIVE"
        self.kp_history: collections.deque[np.ndarray] = collections.deque(maxlen=6)
        self.idle_counter    = 0
        self.active_counter  = 0
        self.fall_counter    = 0
        self.recover_counter = 0
        self.prev_hip_y: Optional[float] = None
        self.last_kps: Optional[np.ndarray] = None   # (17, 3) ROI-local

    def update(self, kps: np.ndarray, bbox_w: float, bbox_h: float) -> None:
        """
        kps      – (17, 3) array of (x, y, conf) in ROI-local pixels
        bbox_w/h – detection-box dimensions in frame pixels
        """
        cfg = self._cfg
        self.last_kps = kps
        self.kp_history.append(kps.copy())

        # ── 1. Keypoint velocity (wrists + ankles) ──────────────────────────
        velocity = 0.0
        if len(self.kp_history) >= 2:
            prev = self.kp_history[-2]
            curr = self.kp_history[-1]
            dists = [
                math.hypot(curr[i, 0] - prev[i, 0], curr[i, 1] - prev[i, 1])
                for i in (KP_L_WRIST, KP_R_WRIST, KP_L_ANKLE, KP_R_ANKLE)
                if curr[i, 2] > 0.3 and prev[i, 2] > 0.3
            ]
            if dists:
                velocity = sum(dists) / len(dists)

        # ── 2. Fall signals ─────────────────────────────────────────────────
        aspect_ratio = bbox_w / max(bbox_h, 1)

        hip_y: Optional[float] = None
        l_hip, r_hip = kps[KP_L_HIP], kps[KP_R_HIP]
        if l_hip[2] > 0.3 and r_hip[2] > 0.3:
            hip_y = (l_hip[1] + r_hip[1]) / 2.0 / max(bbox_h, 1)

        angle_horizontal = False
        l_sh, r_sh = kps[KP_L_SHOULDER], kps[KP_R_SHOULDER]
        if l_sh[2] > 0.3 and r_sh[2] > 0.3 and l_hip[2] > 0.3 and r_hip[2] > 0.3:
            sh_mid = np.array([(l_sh[0] + r_sh[0]) / 2, (l_sh[1] + r_sh[1]) / 2])
            hi_mid = np.array([(l_hip[0] + r_hip[0]) / 2, (l_hip[1] + r_hip[1]) / 2])
            delta  = sh_mid - hi_mid
            angle  = abs(math.degrees(math.atan2(abs(delta[1]), abs(delta[0]) + 1e-6)))
            angle_horizontal = angle < 35

        hip_dropped = (
            hip_y is not None
            and self.prev_hip_y is not None
            and (hip_y - self.prev_hip_y) > cfg.fall_hip_drop_thresh
        )
        if hip_y is not None:
            self.prev_hip_y = hip_y

        fall_signal = (aspect_ratio > cfg.fall_aspect_thresh) or angle_horizontal or hip_dropped

        # ── 3. State machine ────────────────────────────────────────────────
        if self.label == "FALLEN":
            if not fall_signal and velocity > cfg.idle_vel_thresh:
                self.recover_counter += 1
                if self.recover_counter >= cfg.recover_frames:
                    self.label = "ACTIVE"
                    self.recover_counter = 0
            else:
                self.recover_counter = 0
        else:
            if fall_signal:
                self.fall_counter += 1
                self.idle_counter  = 0
                if self.fall_counter >= cfg.fall_confirm_frames:
                    self.label = "FALLEN"
                    self.fall_counter = 0
            else:
                self.fall_counter = 0
                if velocity < cfg.idle_vel_thresh:
                    self.idle_counter   += 1
                    self.active_counter  = 0
                    if self.idle_counter >= cfg.idle_confirm_frames:
                        self.label = "IDLE"
                else:
                    self.active_counter += 1
                    self.idle_counter    = 0
                    if self.active_counter >= cfg.active_confirm_frames:
                        self.label = "ACTIVE"


# ─────────────────────────────────────────────────────────────────────────────
# Drawing helpers
# ─────────────────────────────────────────────────────────────────────────────

def draw_skeleton(
    frame: np.ndarray,
    kps_frame: np.ndarray,
    color: tuple[int, int, int],
    conf_thresh: float = 0.3,
) -> None:
    """Overlay skeleton lines and joint dots. kps_frame must be in frame-absolute coords."""
    for (a, b) in SKELETON:
        if kps_frame[a, 2] > conf_thresh and kps_frame[b, 2] > conf_thresh:
            cv2.line(
                frame,
                (int(kps_frame[a, 0]), int(kps_frame[a, 1])),
                (int(kps_frame[b, 0]), int(kps_frame[b, 1])),
                color, 2,
            )
    for i in range(17):
        if kps_frame[i, 2] > conf_thresh:
            cx, cy = int(kps_frame[i, 0]), int(kps_frame[i, 1])
            cv2.circle(frame, (cx, cy), 4, color, -1)
            cv2.circle(frame, (cx, cy), 4, (255, 255, 255), 1)


def draw_label_banner(
    frame: np.ndarray,
    text: str,
    x1: int, y1: int,
    color: tuple[int, int, int],
) -> None:
    """Draw a filled label banner just above the bounding box."""
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    by = max(y1 - 5, th + 5)
    cv2.rectangle(frame, (x1, by - th - 4), (x1 + tw + 4, by + 2), color, -1)
    cv2.putText(frame, text, (x1 + 2, by - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)


# ─────────────────────────────────────────────────────────────────────────────
# Main detector class
# ─────────────────────────────────────────────────────────────────────────────

DetectionsDict = Dict[int, dict]   # {track_id: {"label", "conf", "bbox"}}

THRESHOLD_FIELDS: tuple[str, ...] = (
    "idle_vel_thresh",
    "idle_confirm_frames",
    "active_confirm_frames",
    "fall_aspect_thresh",
    "fall_hip_drop_thresh",
    "fall_confirm_frames",
    "recover_frames",
)

DEFAULT_STATE_THRESHOLDS: dict[str, float | int] = {
    "idle_vel_thresh": 8.0,
    "idle_confirm_frames": 20,
    "active_confirm_frames": 8,
    "fall_aspect_thresh": 1.15,
    "fall_hip_drop_thresh": 0.30,
    "fall_confirm_frames": 4,
    "recover_frames": 30,
}


class PoseDetector:
    """
    Wraps YOLO detection + YOLO pose estimation + per-track state machine.

    Usage
    ─────
        detector = PoseDetector(Config(...))
        annotated, detections = detector.process_frame(frame)
    """

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.det_model  = YOLO(cfg.det_weights)
        self.pose_model = YOLO(cfg.pose_weights)

        self._track_states: dict[int, TrackState] = {}
        self._kp_cache:     dict[int, np.ndarray] = {}   # frame-abs kps per track
        self._frame_idx = 0

    # ── public ──────────────────────────────────────────────────────────────

    def process_frame(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, DetectionsDict]:
        """
        Run detection (+ pose every cfg.pose_every frames) on *frame*.

        Returns
        ───────
        annotated   – copy of frame with bboxes, skeletons, and labels drawn
        detections  – dict keyed by track id; see module docstring for schema
        """
        cfg = self.cfg
        annotated = frame.copy()
        detections: DetectionsDict = {}

        det_results = self.det_model.track(
            source=frame,
            conf=cfg.det_conf,
            iou=cfg.det_iou,
            imgsz=cfg.det_imgsz,
            device=cfg.device,
            half=cfg.half,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
        )

        r = det_results[0]
        people_count = 0
        state_counts: collections.Counter[str] = collections.Counter()

        if r.boxes is not None and len(r.boxes) > 0:
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            ids   = (
                r.boxes.id.cpu().numpy().astype(int)
                if r.boxes.id is not None
                else [None] * len(boxes)
            )
            people_count = len(boxes)

            for (x1, y1, x2, y2), det_c, tid in zip(boxes, confs, ids):
                x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                if tid is None:
                    continue

                state = self._track_states.setdefault(tid, TrackState(cfg))

                # ── Pose (throttled) ──────────────────────────────────────
                if self._frame_idx % cfg.pose_every == 0:
                    result = self._run_pose_on_crop(frame, x1, y1, x2, y2)
                    if result is not None:
                        kps_frame, kps_local = result
                        self._kp_cache[tid] = kps_frame
                        state.update(kps_local, x2 - x1, y2 - y1)

                label   = state.label
                color   = LABEL_COLORS[label]
                t_color = track_color(tid)

                state_counts[label] += 1

                # ── Drawing ───────────────────────────────────────────────
                cv2.rectangle(annotated, (x1, y1), (x2, y2), t_color, 2)
                if tid in self._kp_cache:
                    draw_skeleton(annotated, self._kp_cache[tid], color)
                draw_label_banner(
                    annotated,
                    f"ID:{tid}  {label}  {det_c:.2f}",
                    x1, y1, color,
                )

                detections[int(tid)] = {
                    "label": label,
                    "conf":  float(det_c),
                    "bbox":  [x1, y1, x2, y2],
                }

        # ── HUD ─────────────────────────────────────────────────────────────
        hud_lines = [
            f"People : {people_count}",
            f"Idle   : {state_counts['IDLE']}",
            f"Fallen : {state_counts['FALLEN']}",
        ]
        for i, line in enumerate(hud_lines):
            cv2.putText(
                annotated, line,
                (10, 22 + i * 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1,
            )

        self._frame_idx += 1
        return annotated, detections

    def get_state_thresholds(self) -> dict[str, float | int]:
        cfg = self.cfg
        return {
            "idle_vel_thresh": float(cfg.idle_vel_thresh),
            "idle_confirm_frames": int(cfg.idle_confirm_frames),
            "active_confirm_frames": int(cfg.active_confirm_frames),
            "fall_aspect_thresh": float(cfg.fall_aspect_thresh),
            "fall_hip_drop_thresh": float(cfg.fall_hip_drop_thresh),
            "fall_confirm_frames": int(cfg.fall_confirm_frames),
            "recover_frames": int(cfg.recover_frames),
        }

    def update_state_thresholds(self, values: dict) -> dict[str, float | int]:
        cfg = self.cfg

        if "idle_vel_thresh" in values:
            cfg.idle_vel_thresh = float(max(0.0, values["idle_vel_thresh"]))

        if "idle_confirm_frames" in values:
            cfg.idle_confirm_frames = int(max(1, values["idle_confirm_frames"]))

        if "active_confirm_frames" in values:
            cfg.active_confirm_frames = int(max(1, values["active_confirm_frames"]))

        if "fall_aspect_thresh" in values:
            cfg.fall_aspect_thresh = float(max(0.1, values["fall_aspect_thresh"]))

        if "fall_hip_drop_thresh" in values:
            cfg.fall_hip_drop_thresh = float(max(0.0, values["fall_hip_drop_thresh"]))

        if "fall_confirm_frames" in values:
            cfg.fall_confirm_frames = int(max(1, values["fall_confirm_frames"]))

        if "recover_frames" in values:
            cfg.recover_frames = int(max(1, values["recover_frames"]))

        return self.get_state_thresholds()

    def reset_state_thresholds(self) -> dict[str, float | int]:
        return self.update_state_thresholds(DEFAULT_STATE_THRESHOLDS)

    # ── private ─────────────────────────────────────────────────────────────

    def _run_pose_on_crop(
        self,
        frame: np.ndarray,
        x1: int, y1: int, x2: int, y2: int,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """
        Crop person ROI, run pose model, return
        (kps_frame_abs, kps_roi_local) or None.
        """
        cfg = self.cfg
        h, w = frame.shape[:2]
        pad  = cfg.pose_pad
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return None

        results = self.pose_model.predict(
            source=crop,
            conf=cfg.pose_conf,
            imgsz=cfg.pose_imgsz,
            device=cfg.device,
            half=cfg.half,
            verbose=False,
        )
        pr = results[0]
        if pr.keypoints is None or len(pr.keypoints.data) == 0:
            return None

        kp_data = pr.keypoints.data.cpu().numpy()   # (N, 17, 3)
        best    = int(np.argmax([kp_data[i, :, 2].mean() for i in range(len(kp_data))]))
        kps     = kp_data[best]                     # (17, 3) ROI-local

        kps_frame      = kps.copy()
        kps_frame[:, 0] += cx1
        kps_frame[:, 1] += cy1

        return kps_frame, kps
