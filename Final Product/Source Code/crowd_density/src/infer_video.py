"""
Inference script for CSRNetLite crowd density estimation on MP4 video.

Usage:
    python infer_video.py input.mp4
    python infer_video.py input.mp4 --output output.mp4
    python infer_video.py input.mp4 --show
    python infer_video.py input.mp4 --show --output output.mp4 --device cuda
"""

import os
import sys
import argparse

sys.path.append(os.path.dirname(__file__))

import cv2
import numpy as np
import torch
from model_csrnet import CSRNetLite


def get_device(requested: str) -> torch.device:
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    elif requested == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(weights_path: str, device: torch.device) -> CSRNetLite:
    model = CSRNetLite()
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict):
        state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    print(f"Loaded model from {weights_path} on {device}")
    return model


# ImageNet stats — must match training
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_frame(frame_bgr: np.ndarray) -> torch.Tensor:
    """Convert BGR frame to ImageNet-normalized RGB tensor (1, 3, H, W)."""
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    frame_rgb = (frame_rgb - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).unsqueeze(0)
    return tensor


def create_blue_to_red_colormap(gray: np.ndarray) -> np.ndarray:
    """
    Create a custom blue-to-red colormap.
    Low values (0) = blue, High values (255) = red.
    """
    # Build a (256, 3) LUT in BGR order
    lut = np.zeros((256, 3), dtype=np.uint8)
    for i in range(256):
        ratio = i / 255.0
        lut[i, 0] = int(255 * (1 - ratio))  # Blue
        lut[i, 1] = 0                        # Green
        lut[i, 2] = int(255 * ratio)         # Red

    # Index directly using grayscale values
    return lut[gray]


def make_heatmap_overlay(
    density: np.ndarray,
    frame_bgr: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Create a clean heatmap overlay on the original frame with blue-to-red colormap.

    density: raw density map (H/4, W/4) from the model (already divided by 100).
    frame_bgr: original video frame.
    alpha: blending factor (0 = only frame, 1 = only heatmap).
    """
    h, w = frame_bgr.shape[:2]

    # Clamp negatives (model can predict small negatives)
    density = np.clip(density, 0, None)

    # Resize density map to frame size first
    density_resized = cv2.resize(density, (w, h), interpolation=cv2.INTER_CUBIC)
    density_resized = np.clip(density_resized, 0, None)

    # Large blur to spread crowd blobs into visible regions
    density_resized = cv2.GaussianBlur(density_resized, (61, 61), 0)

    # Normalize so the hottest spot always hits 1.0
    d_max = density_resized.max()
    if d_max > 1e-6:
        norm_f = (density_resized / d_max).astype(np.float32)
    else:
        norm_f = np.zeros((h, w), dtype=np.float32)

    # Gentle gamma < 1 spreads the red blobs wider (opposite of previous)
    gamma = 0.5
    norm_f = np.power(norm_f, gamma)

    heatmap_gray = (norm_f * 255).astype(np.uint8)

    # Apply custom blue-to-red colormap — background is blue (0), crowds are red (255)
    heatmap_color = create_blue_to_red_colormap(heatmap_gray).astype(np.float32)

    # Blend: blue background at low opacity, red crowd areas at high opacity
    bg_alpha = 0.40                 # subtle blue tint over original image
    crowd_alpha = 0.85              # strong red over crowd areas

    per_pixel_alpha = bg_alpha + norm_f * (crowd_alpha - bg_alpha)
    per_pixel_alpha = np.stack([per_pixel_alpha] * 3, axis=-1)

    frame_f = frame_bgr.astype(np.float32)
    blended = frame_f * (1.0 - per_pixel_alpha) + heatmap_color * per_pixel_alpha

    return np.clip(blended, 0, 255).astype(np.uint8)


def draw_count(frame: np.ndarray, count: float) -> np.ndarray:
    """Draw the estimated count on the frame with a background box."""
    text = f"Count: {count:.1f}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 1.0
    thickness = 2
    margin = 10

    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = margin, margin + th + margin

    # Dark background rectangle
    cv2.rectangle(
        frame,
        (x - margin, y - th - margin),
        (x + tw + margin, y + baseline + margin),
        (0, 0, 0),
        cv2.FILLED,
    )
    # White text
    cv2.putText(frame, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return frame


@torch.no_grad()
def process_video(
    input_path: str,
    weights_path: str,
    output_path: str | None,
    device_name: str,
    show: bool,
    heatmap_alpha: float,
    skip_frames: int,
    display_scale: float,
    playback_delay: int,
    save_heatmaps: bool = False,
):
    device = get_device(device_name)
    model = load_model(weights_path, device)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: cannot open video '{input_path}'")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video: {w}x{h} @ {fps:.1f} fps, {total_frames} frames")

    # Create outputs directory for heatmaps if needed
    outputs_dir = None
    if save_heatmaps:
        outputs_dir = os.path.join(os.path.dirname(__file__), "./csrnet_heatmaps")
        os.makedirs(outputs_dir, exist_ok=True)
        print(f"Saving heatmaps to: {outputs_dir}")

    # Pad dimensions to be divisible by 4 (model output stride)
    pad_h = (4 - h % 4) % 4
    pad_w = (4 - w % 4) % 4

    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        print(f"Writing output to: {output_path}")

    frame_idx = 0
    last_count = 0.0
    last_density = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1

            # Only run inference every N frames for speed
            if (frame_idx - 1) % (skip_frames + 1) == 0:
                # Pad if needed
                if pad_h > 0 or pad_w > 0:
                    padded = cv2.copyMakeBorder(
                        frame, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101
                    )
                else:
                    padded = frame

                tensor = preprocess_frame(padded).to(device)
                density = model(tensor).cpu().numpy()[0, 0]  # (H/4, W/4)

                # Undo the 100x scale applied during training
                density = density / 100.0

                # Crop padding from density map
                dh = h // 4
                dw = w // 4
                density = density[:dh, :dw]

                last_count = float(np.clip(density, 0, None).sum())
                last_density = density

                # Save heatmap if requested
                if outputs_dir is not None:
                    heatmap_only = make_heatmap_overlay(density, frame, alpha=1.0)
                    frame_name = f"heatmap_{frame_idx:06d}.png"
                    heatmap_path = os.path.join(outputs_dir, frame_name)
                    cv2.imwrite(heatmap_path, heatmap_only)

            # Build output frame
            if last_density is not None:
                vis = make_heatmap_overlay(last_density, frame, alpha=heatmap_alpha)
            else:
                vis = frame.copy()
            vis = draw_count(vis, last_count)

            if writer:
                writer.write(vis)

            if show:
                # Resize for display if requested
                if display_scale != 1.0:
                    disp_w = int(vis.shape[1] * display_scale)
                    disp_h = int(vis.shape[0] * display_scale)
                    vis_display = cv2.resize(vis, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
                else:
                    vis_display = vis
                
                cv2.imshow("Crowd Density - CSRNetLite", vis_display)
                key = cv2.waitKey(playback_delay) & 0xFF
                if key == ord("q") or key == 27:  # q or Esc
                    break

            if frame_idx % 100 == 0:
                print(f"  Frame {frame_idx}/{total_frames} | count={last_count:.1f}")

    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

    print(f"\nDone. Processed {frame_idx} frames.")


def main():
    parser = argparse.ArgumentParser(
        description="Run CSRNetLite crowd density estimation on an MP4 video."
    )
    parser.add_argument("input", help="Path to input MP4 video file")
    parser.add_argument(
        "--output", "-o", default=None,
        help="Path to save output MP4 with heatmap overlay (optional)",
    )
    parser.add_argument(
        "--weights", "-w", default="checkpoints/best_csrnet_decent.pt",
        help="Path to model weights (default: checkpoints/best_csrnet_decent.pt)",
    )
    parser.add_argument(
        "--device", "-d", default="cuda",
        choices=["cuda", "mps", "cpu"],
        help="Device to run inference on (default: cuda)",
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Show live preview window",
    )
    parser.add_argument(
        "--alpha", type=float, default=0.5,
        help="Heatmap overlay opacity 0.0-1.0 (default: 0.5)",
    )
    parser.add_argument(
        "--skip", type=int, default=0,
        help="Skip N frames between inferences for speed (default: 0 = every frame)",
    )
    parser.add_argument(
        "--display-scale", type=float, default=0.5,
        help="Scale factor for display window (default: 0.5 = half size)",
    )
    parser.add_argument(
        "--playback-delay", type=int, default=1,
        help="Playback delay in ms (lower = faster, default: 1)",
    )
    parser.add_argument(
        "--save_heatmaps", action="store_true",
        help="Save individual heatmap frames to ../outputs folder",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"Error: input file '{args.input}' not found")
        sys.exit(1)

    process_video(
        input_path=args.input,
        weights_path=args.weights,
        output_path=args.output,
        device_name=args.device,
        show=args.show,
        heatmap_alpha=args.alpha,
        skip_frames=args.skip,
        display_scale=args.display_scale,
        playback_delay=args.playback_delay,
        save_heatmaps=args.save_heatmaps,
    )


if __name__ == "__main__":
    main()
