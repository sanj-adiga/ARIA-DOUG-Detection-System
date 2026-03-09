import argparse
import subprocess
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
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


def preprocess_frame_bgr(frame_bgr: np.ndarray, width: Optional[int], height: Optional[int]) -> torch.Tensor:
    if width and height:
        frame_bgr = cv2.resize(frame_bgr, (width, height), interpolation=cv2.INTER_AREA)
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(frame_rgb).permute(2, 0, 1).float() / 255.0
    return x.unsqueeze(0)


def ffmpeg_probe_size(url: str) -> tuple[int, int]:
    # Tries to get width/height from ffprobe
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
           "-show_entries", "stream=width,height", "-of", "csv=p=0", url]
    out = subprocess.check_output(cmd, text=True).strip()
    w, h = out.split(",")
    return int(w), int(h)


def ffmpeg_frames(url: str, w: int, h: int):
    cmd = [
        "ffmpeg",
        "-loglevel", "error",
        "-i", url,
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-"
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10**8)

    frame_size = w * h * 3
    try:
        while True:
            raw = proc.stdout.read(frame_size)
            if len(raw) != frame_size:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3))
            yield frame
    finally:
        proc.kill()


@torch.no_grad()
def infer_count(model: nn.Module, x: torch.Tensor) -> float:
    density = model(x)
    return float(density.sum().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://10.42.0.1:8000/video")
    ap.add_argument("--weights", default="checkpoints/best_csrnet.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--every", type=int, default=1)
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

    # Determine stream size (ffprobe)
    try:
        w, h = ffmpeg_probe_size(args.url)
    except Exception:
        # fallback if probing fails
        w, h = 640, 480

    print(f"[ffmpeg] stream size: {w}x{h}")

    frame_idx = 0
    for frame in ffmpeg_frames(args.url, w, h):
        frame_idx += 1
        if args.every > 1 and (frame_idx % args.every) != 0:
            if args.show:
                cv2.imshow("Stream", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            continue

        x = preprocess_frame_bgr(frame, args.width, args.height).to(device)
        count = infer_count(model, x) / 100.0  # undo the 100x density scale from training

        print(f"{time.time():.3f} count={count:.3f}")

        if args.show:
            vis = frame.copy()
            cv2.putText(vis, f"Count: {count:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imshow("CSRNetLite (FFmpeg)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
