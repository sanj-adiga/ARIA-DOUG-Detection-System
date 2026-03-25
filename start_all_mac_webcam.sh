#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────
#  Start all services for the Drone Dashboard (macOS/Linux)
#  *** USB WEBCAM variant — uses local camera instead of RTSP ***
#    1. Stream Server        (Flask,   port 8890)
#    2. MAVLink Radio Bridge (FastAPI, port 8765)
#    3. UI Frontend          (Vite,    port 8080)
# ──────────────────────────────────────────────────────────

set -e

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
DASHBOARD_DIR="$ROOT_DIR/src/prototypes/drone_dashboard"
PYTHON_SERVER_DIR="$DASHBOARD_DIR/python_server"

# USB camera device index (0 = first camera, 1 = second, etc.)
# If the wrong camera is selected, try changing this to 1 or 2.
CAMERA_INDEX=0

# Hardcoded GPS: Western University, 1151 Richmond St, London, ON N6A 3K7
export FAKE_GPS_LAT=43.007410856323446
export FAKE_GPS_LON=-81.27658824232978

# Demo videos: pre-recorded MP4s played through ML when toggle is OFF
export DEMO_VIDEOS_DIR="$ROOT_DIR/src/prototypes/drone_dashboard/python_server/demo-videos"

# Crowd-density live stream: use the webcam via stream_server snapshot endpoint
# Both the ML toggle (CameraFeed) and the heatmap livestream (CrowdDensitySlideshow) use the same webcam source, set by CAMERA_INDEX below.
export DENSITY_STREAM_URL="http://localhost:8890/snapshot"

# Crowd-density heatmap videos: pre-load from folder on startup
export HEATMAP_VIDEOS_DIR="$PYTHON_SERVER_DIR/heatmap-videos"

cleanup() {
    echo ""
    echo "Shutting down all services..."
    kill 0 2>/dev/null
    wait 2>/dev/null
    echo "All services stopped."
}
trap cleanup EXIT INT TERM

# ── 1. Stream Server (Flask on port 8890) ──────────────────
echo "[stream_server] Starting on port 8890 (USB camera $CAMERA_INDEX)..."
# The --source argument controls the USB webcam device for ALL video feeds (ML toggle and heatmap livestream)
(cd "$PYTHON_SERVER_DIR" && python3 stream_server.py --source "$CAMERA_INDEX") &

# ── 2. MAVLink Radio Bridge (FastAPI on port 8765) ─────────
echo "[mavlink_bridge] Starting on port 8765..."
(cd "$PYTHON_SERVER_DIR" && python3 -m uvicorn mavlink_radio_bridge:app --host 0.0.0.0 --port 8765 --reload) &

# ── 3. UI Frontend (Vite dev server on port 8080) ──────────
echo "[frontend] Starting on port 8080..."
(cd "$DASHBOARD_DIR" && npm run dev) &

echo ""
echo "════════════════════════════════════════════════════"
echo "  All services started (USB webcam mode):"
echo "    Stream Server   → http://localhost:8890"
echo "    MAVLink Bridge  → http://localhost:8765"
echo "    Frontend UI     → http://localhost:8080"
echo ""
echo "  Press Ctrl+C to stop all services."
echo "════════════════════════════════════════════════════"
echo ""

wait
