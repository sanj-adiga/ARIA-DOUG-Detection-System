import argparse
import subprocess
import time
import threading
import cv2
import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Optional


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


def ffmpeg_probe_size(url: str):
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
           "-show_entries", "stream=width,height", "-of", "csv=p=0", url]
    out = subprocess.check_output(cmd, text=True).strip()
    w, h = out.split(",")
    return int(w), int(h)


class LatestFrameGrabber:
    def __init__(self, url: str, w: int, h: int):
        self.url = url
        self.w = w
        self.h = h
        self.frame_size = w * h * 3

        self._lock = threading.Lock()
        self._latest_frame = None
        self._latest_ts = 0.0
        self._stop = threading.Event()

        self._cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-fflags", "nobuffer",
            "-flags", "low_delay",
            "-strict", "experimental",
            "-an",
            "-i", url,
            "-vf", "scale=%d:%d" % (w, h),
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-"
        ]
        self._proc = None
        self._thread = None

    def start(self):
        self._proc = subprocess.Popen(self._cmd, stdout=subprocess.PIPE, bufsize=10**6)
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        try:
            if self._proc:
                self._proc.kill()
        except Exception:
            pass

    def get_latest(self):
        with self._lock:
            if self._latest_frame is None:
                return None, 0.0
            return self._latest_frame.copy(), self._latest_ts

    def _reader_loop(self):
        assert self._proc is not None and self._proc.stdout is not None
        stdout = self._proc.stdout
        try:
            while not self._stop.is_set():
                raw = stdout.read(self.frame_size)
                if len(raw) != self.frame_size:
                    break
                frame = np.frombuffer(raw, dtype=np.uint8).reshape((self.h, self.w, 3))
                ts = time.time()
                with self._lock:
                    self._latest_frame = frame
                    self._latest_ts = ts
        finally:
            self.stop()


def parse_roi(roi_str: str):
    parts = [p.strip() for p in roi_str.split(",")]
    if len(parts) != 4:
        raise ValueError("ROI must be 'x1,y1,x2,y2'")
    x1, y1, x2, y2 = [int(float(p)) for p in parts]
    return x1, y1, x2, y2


def roi_sum_from_density(density: torch.Tensor, roi_in_orig, info: PreprocessInfo) -> float:
    _, _, hout, wout = density.shape

    x1o, y1o, x2o, y2o = roi_in_orig
    x1o, x2o = sorted((x1o, x2o))
    y1o, y2o = sorted((y1o, y2o))

    x1o = max(0, min(info.orig_w - 1, x1o))
    x2o = max(0, min(info.orig_w, x2o))
    y1o = max(0, min(info.orig_h - 1, y1o))
    y2o = max(0, min(info.orig_h, y2o))

    sx = info.in_w / info.orig_w
    sy = info.in_h / info.orig_h

    x1i = int(round(x1o * sx))
    x2i = int(round(x2o * sx))
    y1i = int(round(y1o * sy))
    y2i = int(round(y2o * sy))

    dx = wout / info.in_w
    dy = hout / info.in_h

    x1d = int(np.floor(x1i * dx))
    x2d = int(np.ceil(x2i * dx))
    y1d = int(np.floor(y1i * dy))
    y2d = int(np.ceil(y2i * dy))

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
        self.warn_on = warn_on
        self.warn_off = warn_off
        self.crit_on = crit_on
        self.crit_off = crit_off
        self.min_duration_sec = min_duration_sec
        self.cooldown_sec = cooldown_sec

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
            if metric >= self.crit_on and self._above_crit_since and (now - self._above_crit_since) >= self.min_duration_sec:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://10.42.0.1:8000/video")
    ap.add_argument("--weights", default="checkpoints/best_csrnet.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)

    ap.add_argument("--infer_fps", type=float, default=3.0)
    ap.add_argument("--roi", type=str, default=None)

    ap.add_argument("--ema_alpha", type=float, default=0.30)

    ap.add_argument("--warn_on", type=float, default=30.0)
    ap.add_argument("--warn_off", type=float, default=25.0)
    ap.add_argument("--crit_on", type=float, default=45.0)
    ap.add_argument("--crit_off", type=float, default=40.0)

    ap.add_argument("--min_duration_sec", type=float, default=1.0)
    ap.add_argument("--cooldown_sec", type=float, default=10.0)

    ap.add_argument("--show", action="store_true")
    ap.add_argument("--full_model", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device)

    if args.full_model:
        model = torch.load(args.weights, map_location=device)
    else:
        model = CSRNetLite()
        state = torch.load(args.weights, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if isinstance(state, dict):
            state = {k.replace("module.", ""): v for k, v in state.items()}
        model.load_state_dict(state, strict=True)

    model.to(device).eval()

    try:
        w, h = ffmpeg_probe_size(args.url)
    except Exception:
        w, h = 640, 480

    print(f"[ffmpeg] stream size: {w}x{h}")

    roi = parse_roi(args.roi) if args.roi else None

    grabber = LatestFrameGrabber(args.url, w, h)
    grabber.start()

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

    last_processed_ts = 0.0
    next_infer_time = 0.0
    infer_period = 1.0 / max(0.1, float(args.infer_fps))

    try:
        while True:
            now = time.time()
            if now < next_infer_time:
                time.sleep(min(0.01, next_infer_time - now))
                continue
            next_infer_time = now + infer_period

            frame, ts = grabber.get_latest()
            if frame is None:
                continue
            if ts <= last_processed_ts:
                continue
            last_processed_ts = ts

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

                cv2.imshow("CSRNetLite (Latest Frame)", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        grabber.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
