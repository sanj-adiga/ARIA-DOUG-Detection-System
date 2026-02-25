# Drone Dashboard

A Vite-based dashboard for monitoring and controlling drones via a Raspberry Pi server.

## Overview

The Raspberry Pi acts as the central communication hub between the flight controller, camera system, and the ground station dashboard.

It provides:

- A telemetry API endpoint consumed by the frontend
- A raw camera video stream
- An ML-annotated video stream (currently mock-integrated)
- Offline map tiles for GPS tracking without internet connectivity
- A Wi-Fi access point for direct ground station connection

---

## Prerequisites

- **Raspberry Pi**: Python 3.x installed
- **Development Machine**: Node.js and npm installed

---

## Project Structure

```
drone_dashboard/
├── python_server/
│   ├── create_ap.py      # Wi-Fi access point setup
│   ├── server.py         # Telemetry server
│   └── stream_server.py  # Camera streaming server
└── src/                  # Vite application source code
    ├── components/drone/ # Drone-specific UI components
    └── pages/           # Application pages
```

---

## Setup and Running

### 1. Raspberry Pi Backend Setup

On your Raspberry Pi, navigate to the `python_server` directory. You only need to put the Python scripts from the `python_server` directory onto the Pi.

#### Start Wi-Fi Access Point

```bash
python python_server/create_ap.py
```

This creates a Wi-Fi network named "Pi-Drone" with default gateway IP `10.42.0.1`.

#### Start Telemetry Server

```bash
python python_server/server.py
```

The telemetry server runs at `http://10.42.0.1/telemetry` and handles drone communication.

#### Start Stream Server

```bash
python python_server/stream_server.py
```

This serves both raw and ML-annotated video streams.

---

### 2. Network Configuration

#### Get the Raspberry Pi IP Address

On the Pi, open the terminal and type:

```bash
hostname -I
# This will output the IP of the Pi (should be 10.42.0.1 after create_ap.py has run)
```

#### Configure Frontend Video URLs

Navigate to `src/components/drone/CameraFeed.tsx` and update the video stream URLs:

```typescript
const RAW_URL = "http://10.42.0.1:8889/cam";
const BOX_URL = "http://10.42.0.247:8890/cam_boxes_page";
```

**Default Network Configuration:**

- Raspberry Pi IP: `10.42.0.1`
- Ground Station IP: `10.42.0.247`
- Raw video port: `8889`
- ML stream port: `8890`

If these values change, update the frontend constants accordingly.

---

### 3. Vite Dashboard Setup

On your development machine, in the main project directory:

```bash
# Install dependencies (first time only)
npm install

# Start the development server
npm run dev
```

The Vite dashboard will be available at `http://localhost:8080`.

---

## Services

### 1. Telemetry Server (`server.py`)

Runs the main backend API on the Raspberry Pi.

**Telemetry Endpoint:**

```
http://10.42.0.1/telemetry
```

The frontend dashboard polls this endpoint to receive flight data.

**Data Flow:**

```
Pixhawk → Raspberry Pi → /telemetry → Frontend
```

---

### 2. Stream Server (`stream_server.py`)

Handles camera streaming and ML video forwarding.

#### Raw Camera Stream

Served at:

```
http://10.42.0.1:8889/cam
```

#### ML Annotated Stream

Served at:

```
http://10.42.0.247:8890/cam_boxes_page
```

**Notes:**

- `stream_server.py` currently runs a mock ML model
- Full ML model integration is pending
- The actual ML model runs on the ground station
- The Raspberry Pi forwards or serves the annotated stream

---

### 3. Wi-Fi Access Point (`create_ap.py`)

Creates and manages the Raspberry Pi access point.

**Default gateway IP:** `10.42.0.1`

The ground station connects to this network to access telemetry and video streams.

---

### 4. Offline Map Tiles (`server.py`)

Serves pre-downloaded MBTiles for offline mapping capability.

#### Map Tile Endpoint

Served at:

```
http://10.42.0.1:8000/tiles/{z}/{x}/{y}.png
```

Frontend reference (in `OfflineDroneMap.tsx`):

```typescript
const TILE_URL = "http://10.42.0.1:8000/tiles/{z}/{x}/{y}.png";
```

**Purpose:**

The system uses offline map tiles to enable GPS tracking and visualization without requiring internet connectivity. This is critical for drone operations in remote areas or when operating on the isolated Pi-Drone network.

**Features:**

- Displays drone current position with marker
- Renders GPS trail polyline showing flight path history
- Supports manual markers for waypoints or points of interest
- Interactive map with zoom and pan capabilities using Leaflet

**Data Flow:**

```
MBTiles file → Raspberry Pi → /tiles/{z}/{x}/{y}.png → Frontend Map
GPS data → Telemetry → Map markers and polyline
```

**Setup:**

1. Place your `.mbtiles` file on the Raspberry Pi
2. Configure `server.py` to serve tiles from the MBTiles file
3. Ensure the tile endpoint matches the `TILE_URL` in `OfflineDroneMap.tsx`

The frontend automatically requests map tiles as users pan and zoom, with all tiles served locally from the Raspberry Pi.

---

## Usage

1. Ensure the Raspberry Pi server is running and accessible
2. Connect to the Raspberry Pi Wi-Fi network named "Pi-Drone" on a separate computer
3. Start the Vite development server on your development machine
4. Open the dashboard in your browser
5. Monitor drone status, GPS data, and camera feed through the interface (ensure a webcam is plugged into the Raspberry Pi)

Once everything is running and the frontend device is connected to the Pi, the live video feed will automatically show up.

---

## Current Status

- Telemetry endpoint functional
- Raw camera streaming functional
- Offline map tiles functional
- ML stream currently uses a mock model
- Full ML integration pending

---

## Summary

The Drone Dashboard system enables:

- Real-time telemetry monitoring from the flight controller
- Live raw camera video streaming
- ML-annotated video forwarding (in development)
- Offline GPS mapping and flight path visualization
- Direct Wi-Fi network connection between drone and ground station

The Raspberry Pi acts as the networking and streaming bridge between the drone hardware and the ground station dashboard.