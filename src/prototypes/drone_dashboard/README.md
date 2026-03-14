# Drone Dashboard

Ground-station web dashboard (Vite + React + TypeScript) for drone telemetry, command/control, offline mapping, and live video.

This folder is a self-contained prototype app: it includes the frontend under `src/` and a Python backend prototype under `python_server/`.

## Tech stack

- Frontend: Vite + React 18 + TypeScript, TailwindCSS, shadcn/ui
- Routing/data: react-router, @tanstack/react-query
- Maps: Leaflet + react-leaflet (offline tiles)
- Backend prototypes: Flask (telemetry/tiles/commands, video + detections), FastAPI (radio bridge prototype)

## Project layout

```
drone_dashboard/
    python_server/          # Backend prototypes (run on Pi or locally)
    public/                 # Static assets
    src/                    # React app
    docs/                   # Notes/screenshots (if any)
```

## Frontend quickstart

Prereqs: Node.js 18+.

```bash
# from drone_dashboard/
npm install
npm run dev
```

- Dev server: http://localhost:8080
- Build: `npm run build`
- Preview production build: `npm run preview`
- Lint: `npm run lint`

Notee: this repo includes both `package-lock.json` and `bun.lockb`. Use npm by default (matches the lockfile most people have), or Bun if that’s what your machine is set up for.

## Backend quickstart (Python prototypes)

All backend scripts live under `python_server/`.

### 1) Telemetry + offline tiles + basic commands (Flask)

Runs:

- `GET /telemetry` (dashboard polling)
- `GET /tiles/{z}/{x}/{y}.png` (offline map tiles)
- `POST /command/*` (arm/disarm/mode/rtl/land)

Default port in code: `8000`.

```bash
# from drone_dashboard/
python -m venv .venv

# activate (pick one)
# PowerShell:
.venv\Scripts\Activate.ps1
# cmd.exe:
.venv\Scripts\activate.bat
# Git Bash:
source .venv/Scripts/activate

pip install -r python_server/requirements.txt
python python_server/server.py
```

Health check: http://localhost:8000/health

MBTiles status: http://localhost:8000/mbtiles_status

### 2) Live video + detection overlays (Flask + OpenCV + Ultralytics)

Runs (single port):

- `GET /cam` (MJPEG raw)
- `GET /cam_boxes` (MJPEG annotated)
- `GET /detections` (JSON counters)

Default port in code: `8890`.

```bash
# webcam
python python_server/stream_server.py --source 0 --port 8890

# or a file (handy for demos)
python python_server/stream_server.py --source python_server/input_1080p.mp4 --port 8890 #This is an example file name, feel free to use any crowd drone footage, just make sure the resolution is 1080p max
```

Try in a browser:

- http://localhost:8890/cam_page
- http://localhost:8890/cam_boxes_page

### 3) Radio bridge prototype (FastAPI)

`python_server/mavlink_radio_bridge.py` defines a FastAPI `app`, intended to be run with Uvicorn (no `__main__` block).

Example:

```bash
pip install -r python_server/requirements.txt
cd python_server
uvicorn mavlink_radio_bridge:app --host 0.0.0.0 --port 8765
```

## Configure the frontend endpoints

The frontend currently uses hard-coded URLs in a few components (not env vars yet). If your backend is not on the same machine/port, update these constants:

- Telemetry/commands/tiles base URL: `http://localhost:8765`
    - `src/components/drone/DroneInterface.tsx`
    - `src/components/drone/DroneMapContainer.tsx`
    - `src/components/drone/OfflineDroneMap.tsx`

- Video URLs:
    - `src/components/drone/CameraFeed.tsx`

Important: the default Flask telemetry server in `python_server/server.py` currently runs on **port 8000**, while the React code points at **8765**. Either:

1) Run a backend on `8765` (e.g., Uvicorn for the FastAPI prototype), or
2) Change the React constants to `http://localhost:8000`.

Similarly, `python_server/stream_server.py` serves both `/cam` and `/cam_boxes` on the **same port** (default `8890`). If the raw feed isn’t showing, check the `RAW_URL`/`MJPEG_URL` constants in `CameraFeed.tsx`.

## Raspberry Pi notes

- `python_server/create_ap.py` uses `nmcli` to create an AP named `Pi-Drone`.
- The video/detection stack (`torch`, `ultralytics`, `opencv-python`) can be heavy on a Pi. For Pi deployments, expect to tune model sizes, run on a more capable ground station, or treat `stream_server.py` as a local-dev demo.

## What’s implemented

- Live telemetry polling + UI panels
- Offline map tile rendering + flight trail
- Basic command endpoints on the Flask telemetry server
- MJPEG streaming endpoints with optional detection overlays

If you want, I can also:

- Convert hard-coded URLs to Vite env vars (`VITE_API_BASE`, `VITE_STREAM_BASE`) and update the code accordingly.
- Align the Python ports to the frontend defaults (or vice versa) so it “just works” out of the box.