import argparse
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn


# Try to import your model definition; fallback to local copy if import fails.
try:
    from model_csrnet import CSRNetLite  # type: ignore
except Exception:
    class CSRNetLite(nn.Module):
        def __init__(self):
            super().__init__()
            self.frontend = nn.Sequential(
                nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),

                nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),

                nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),

                nn.Conv2d(256, 512, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
            )
            self.backend = nn.Sequential(
                nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
                nn.Conv2d(512, 256, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
                nn.Conv2d(256, 128, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
                nn.Conv2d(128, 64, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            )
            self.head = nn.Conv2d(64, 1, 1)

        def forward(self, x):
            x = self.frontend(x)
            x = self.backend(x)
            x = self.head(x)
            return x


@dataclass
class PreprocessInfo:
    orig_w: int
    orig_h: int
    in_w: int
    in_h: int
    area_scale_to_orig: float


def preprocess_frame_bgr(frame_bgr: np.ndarray, width: Optional[int], height: Optional[int]):
    orig_h, orig_w = frame_bgr.shape[:2]
    in_w, in_h = orig_w, orig_h

    if width and height:
        frame_bgr = cv2.resize(frame_bgr, (width, height), interpolation=cv2.INTER_AREA)
        in_w, in_h = width, height

    # Critical fix: scale density sum back to original area if resized
    area_scale_to_orig = float((orig_w * orig_h) / (in_w * in_h))

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(frame_rgb).permute(2, 0, 1).float() / 255.0

    info = PreprocessInfo(
        orig_w=orig_w,
        orig_h=orig_h,
        in_w=in_w,
        in_h=in_h,
        area_scale_to_orig=area_scale_to_orig,
    )
    return x.unsqueeze(0), info


def parse_roi(roi_str: str):
    parts = [p.strip() for p in roi_str.split(",")]
    if len(parts) != 4:
        raise ValueError('ROI must be "x1,y1,x2,y2"')
    x1, y1, x2, y2 = [int(float(p)) for p in parts]
    return x1, y1, x2, y2


def roi_sum_from_density(density: torch.Tensor, roi_in_orig, info: PreprocessInfo) -> float:
    # density: (1,1,Hout,Wout)
    _, _, hout, wout = density.shape

    x1o, y1o, x2o, y2o = roi_in_orig
    x1o, x2o = sorted((x1o, x2o))
    y1o, y2o = sorted((y1o, y2o))

    # Clamp to original frame
    x1o = max(0, min(info.orig_w - 1, x1o))
    x2o = max(1, min(info.orig_w, x2o))
    y1o = max(0, min(info.orig_h - 1, y1o))
    y2o = max(1, min(info.orig_h, y2o))

    # Map ROI from original -> resized input coords
    sx = info.in_w / info.orig_w
    sy = info.in_h / info.orig_h
    x1i = int(round(x1o * sx))
    x2i = int(round(x2o * sx))
    y1i = int(round(y1o * sy))
    y2i = int(round(y2o * sy))

    # Map resized input coords -> density map coords
    dx = wout / info.in_w
    dy = hout / info.in_h
    x1d = int(np.floor(x1i * dx))
    x2d = int(np.ceil(x2i * dx))
    y1d = int(np.floor(y1i * dy))
    y2d = int(np.ceil(y2i * dy))

    # Clamp to density bounds
    x1d = max(0, min(wout - 1, x1d))
    x2d = max(1, min(wout, x2d))
    y1d = max(0, min(hout - 1, y1d))
    y2d = max(1, min(hout, y2d))

    patch = density[0, 0, y1d:y2d, x1d:x2d]
    return float(patch.sum().item())


class EMA:
    def __init__(self, alpha: float):
        self.alpha = float(alpha)
        self.value = None

    def update(self, x: float) -> float:
        if self.value is None:
            self.value = float(x)
        else:
            self.value = self.alpha * float(x) + (1.0 - self.alpha) * self.value
        return self.value


class AlertStateMachine:
    def __init__(self, warn_on, warn_off, crit_on, crit_off, min_duration_sec, cooldown_sec):
        self.warn_on = float(warn_on)
        self.warn_off = float(warn_off)
        self.crit_on = float(crit_on)
        self.crit_off = float(crit_off)
        self.min_duration_sec = float(min_duration_sec)
        self.cooldown_sec = float(cooldown_sec)

        self.state = "OK"
        self._above_warn_since = None
        self._above_crit_since = None
        self._last_notify_ts = 0.0

    def _can_notify(self, now: float) -> bool:
        return (now - self._last_notify_ts) >= self.cooldown_sec

    def update(self, metric: float, now: float):
        if metric >= self.warn_on:
            self._above_warn_since = self._above_warn_since or now
        else:
            self._above_warn_since = None

        if metric >= self.crit_on:
            self._above_crit_since = self._above_crit_since or now
        else:
            self._above_crit_since = None

        msg = None

        if self.state == "OK":
            if self._above_crit_since and (now - self._above_crit_since) >= self.min_duration_sec:
                self.state = "CRIT"
                if self._can_notify(now):
                    msg = "CRITICAL"
            elif self._above_warn_since and (now - self._above_warn_since) >= self.min_duration_sec:
                self.state = "WARN"
                if self._can_notify(now):
                    msg = "WARNING"

        elif self.state == "WARN":
            if self._above_crit_since and (now - self._above_crit_since) >= self.min_duration_sec:
                self.state = "CRIT"
                if self._can_notify(now):
                    msg = "CRITICAL"
            elif metric <= self.warn_off:
                self.state = "OK"
                msg = "BACK_TO_OK"

        elif self.state == "CRIT":
            if metric <= self.crit_off:
                if metric <= self.warn_off:
                    self.state = "OK"
                    msg = "BACK_TO_OK"
                else:
                    self.state = "WARN"
                    msg = "DOWNGRADED_TO_WARN"
            else:
                if self._can_notify(now):
                    msg = "CRITICAL"

        if msg is not None:
            self._last_notify_ts = now
        return msg


@torch.no_grad()
def infer_density(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return model(x)


def get_video_fps(cap: cv2.VideoCapture) -> float:
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 1e-3:
        return 30.0
    return float(fps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Path to .mp4 or other video file")
    ap.add_argument("--weights", default="checkpoints/best_csrnet.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)

    ap.add_argument("--infer_fps", type=float, default=3.0)
    ap.add_argument("--realtime", action="store_true", help="Sleep to simulate real-time playback")
    ap.add_argument("--loop", action="store_true", help="Loop video when it ends")

    ap.add_argument("--roi", type=str, default=None)

    ap.add_argument("--ema_alpha", type=float, default=0.30)

    ap.add_argument("--warn_on", type=float, default=30.0)
    ap.add_argument("--warn_off", type=float, default=25.0)
    ap.add_argument("--crit_on", type=float, default=45.0)
    ap.add_argument("--crit_off", type=float, default=40.0)
    ap.add_argument("--min_duration_sec", type=float, default=1.0)
    ap.add_argument("--cooldown_sec", type=float, default=10.0)

    ap.add_argument("--show", action="store_true")
    ap.add_argument("--seek_sec", type=float, default=0.0, help="Start position (seconds)")
    args = ap.parse_args()

    device = torch.device(args.device)

    model = CSRNetLite()
    state = torch.load(args.weights, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict):
        state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    roi = parse_roi(args.roi) if args.roi else None

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    src_fps = get_video_fps(cap)
    infer_period = 1.0 / max(0.1, float(args.infer_fps))

    if args.seek_sec > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.seek_sec * 1000.0)

    # Frame dropping: process ~infer_fps from the file regardless of source fps
    # Example: 30 fps source, infer_fps=3 => take every 10th frame
    step = max(1, int(round(src_fps / max(0.1, float(args.infer_fps)))))

    ema_total = EMA(alpha=args.ema_alpha)
    ema_roi = EMA(alpha=args.ema_alpha)
    alerts = AlertStateMachine(
        warn_on=args.warn_on,
        warn_off=args.warn_off,
        crit_on=args.crit_on,
        crit_off=args.crit_off,
        min_duration_sec=args.min_duration_sec,
        cooldown_sec=args.cooldown_sec,
    )

    frame_idx = 0
    next_infer_time = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if args.loop:
                    cap.release()
                    cap = cv2.VideoCapture(args.video)
                    if args.seek_sec > 0:
                        cap.set(cv2.CAP_PROP_POS_MSEC, args.seek_sec * 1000.0)
                    frame_idx = 0
                    continue
                break

            frame_idx += 1

            # Drop frames to match infer_fps
            if (frame_idx % step) != 0:
                if args.show:
                    # Optional: show raw playback without inference
                    cv2.imshow("Video (raw)", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                continue

            # Optional real-time pacing
            if args.realtime:
                now = time.time()
                if now < next_infer_time:
                    time.sleep(max(0.0, next_infer_time - now))
                next_infer_time = time.time() + infer_period

            x, info = preprocess_frame_bgr(frame, args.width, args.height)
            x = x.to(device)

            density = infer_density(model, x)

            total_count = float(density.sum().item()) / 100.0 * info.area_scale_to_orig
            total_count_s = ema_total.update(total_count)

            roi_count_s = None
            if roi is not None:
                roi_count = roi_sum_from_density(density, roi, info) / 100.0 * info.area_scale_to_orig
                roi_count_s = ema_roi.update(roi_count)

            metric = roi_count_s if roi_count_s is not None else total_count_s
            now = time.time()
            alert_msg = alerts.update(metric=float(metric), now=now)

            if roi is not None:
                print(f"{now:.3f} total={total_count_s:.2f} roi={roi_count_s:.2f} state={alerts.state}")
            else:
                print(f"{now:.3f} total={total_count_s:.2f} state={alerts.state}")

            if alert_msg:
                print(f"[ALERT] {alert_msg} metric={metric:.2f} (state={alerts.state})")

            if args.show:
                vis = frame.copy()
                cv2.putText(vis, f"Total: {total_count_s:.1f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

                if roi is not None and roi_count_s is not None:
                    x1, y1, x2, y2 = roi
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 0), 2)
                    cv2.putText(vis, f"ROI: {roi_count_s:.1f}", (10, 65),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)

                cv2.putText(vis, f"STATE: {alerts.state}", (10, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

                cv2.imshow("CSRNetLite (MP4 test)", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
