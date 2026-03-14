#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────
#  Start all services for the Drone Dashboard (macOS/Linux)
#    1. Stream Server        (Flask,   port 8890)
#    2. MAVLink Radio Bridge (FastAPI, port 8765)
#    3. UI Frontend          (Vite,    port 8080)
# ──────────────────────────────────────────────────────────

set -e

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
DASHBOARD_DIR="$ROOT_DIR/src/prototypes/drone_dashboard"
PYTHON_SERVER_DIR="$DASHBOARD_DIR/python_server"

cleanup() {
    echo ""
    echo "Shutting down all services..."
    kill 0 2>/dev/null
    wait 2>/dev/null
    echo "All services stopped."
}
trap cleanup EXIT INT TERM

# ── 1. Stream Server (Flask on port 8890) ──────────────────
echo "[stream_server] Starting on port 8890..."
(cd "$PYTHON_SERVER_DIR" && python3 stream_server.py --source rtsp://10.42.0.1:8554/cam) &

# ── 2. MAVLink Radio Bridge (FastAPI on port 8765) ─────────
echo "[mavlink_bridge] Starting on port 8765..."
(cd "$PYTHON_SERVER_DIR" && python3 -m uvicorn mavlink_radio_bridge:app --host 0.0.0.0 --port 8765 --reload) &

# ── 3. UI Frontend (Vite dev server on port 8080) ──────────
echo "[frontend] Starting on port 8080..."
(cd "$DASHBOARD_DIR" && npm run dev) &

echo ""
echo "════════════════════════════════════════════════════"
echo "  All services started:"
echo "    Stream Server   → http://localhost:8890"
echo "    MAVLink Bridge  → http://localhost:8765"
echo "    Frontend UI     → http://localhost:8080"
echo ""
echo "  Press Ctrl+C to stop all services."
echo "════════════════════════════════════════════════════"
echo ""

wait
