from flask import Flask, Response, jsonify, abort
from flask_cors import CORS
import cv2
import time
import sqlite3
import math
import os
import threading

app = Flask(__name__)
CORS(app)

# =========================================================
# PATHS
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MBTILES_PATH = os.path.join(BASE_DIR, "maps", "offline.mbtiles")

# =========================================================
# MBTILES SETTINGS
# =========================================================
# If map is blank but mbtiles_status shows tiles exist, toggle this.
MBTILES_ASSUME_TMS = True

# Small in-memory cache
TILE_CACHE = {}
TILE_CACHE_MAX = 500


def _tile_cache_get(key):
    return TILE_CACHE.get(key)


def _tile_cache_put(key, value):
    TILE_CACHE[key] = value
    if len(TILE_CACHE) > TILE_CACHE_MAX:
        TILE_CACHE.pop(next(iter(TILE_CACHE)))


def _mbtiles_get_tile(z: int, x: int, y: int):
    if not os.path.exists(MBTILES_PATH):
        return None, None

    # Leaflet requests XYZ; many MBTiles store TMS
    tile_y = (2 ** z - 1) - y if MBTILES_ASSUME_TMS else y

    cache_key = (z, x, y, MBTILES_ASSUME_TMS)
    cached = _tile_cache_get(cache_key)
    if cached is not None:
        return cached  # (bytes, mimetype)

    con = sqlite3.connect(MBTILES_PATH)
    cur = con.cursor()
    cur.execute(
        "SELECT tile_data FROM tiles WHERE zoom_level=? AND tile_column=? AND tile_row=?",
        (z, x, tile_y),
    )
    row = cur.fetchone()
    con.close()

    if row is None:
        return None, None

    data = row[0]

    # Detect png vs jpg by magic bytes
    if len(data) >= 2 and data[0] == 0xFF and data[1] == 0xD8:
        mimetype = "image/jpeg"
    elif len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n":
        mimetype = "image/png"
    else:
        mimetype = "image/png"

    _tile_cache_put(cache_key, (data, mimetype))
    return data, mimetype


@app.route("/tiles/<int:z>/<int:x>/<int:y>.png")
def tiles(z, x, y):
    data, mimetype = _mbtiles_get_tile(z, x, y)
    if data is None:
        abort(404)
    return Response(data, mimetype=mimetype)


@app.route("/mbtiles_status")
def mbtiles_status():
    """Debug endpoint: confirms MBTiles path, tile counts, zoom range."""
    out = {
        "mbtiles_path": MBTILES_PATH,
        "exists": os.path.exists(MBTILES_PATH),
        "assume_tms": MBTILES_ASSUME_TMS,
    }
    if not out["exists"]:
        return jsonify(out)

    try:
        con = sqlite3.connect(MBTILES_PATH)
        cur = con.cursor()
        cur.execute("SELECT COUNT(1) FROM tiles")
        out["tile_count"] = cur.fetchone()[0]
        cur.execute("SELECT MIN(zoom_level), MAX(zoom_level) FROM tiles")
        out["zoom_min"], out["zoom_max"] = cur.fetchone()

        # optional metadata bounds
        try:
            cur.execute("SELECT value FROM metadata WHERE name='bounds'")
            r = cur.fetchone()
            out["bounds_metadata"] = r[0] if r else None
        except Exception:
            out["bounds_metadata"] = None

        con.close()
    except Exception as e:
        out["error"] = str(e)

    return jsonify(out)


# =========================================================
# TELEMETRY SETTINGS
# =========================================================
# This is the point you want everything centered around initially:
CURRENT_LAT = 43.00896
CURRENT_LNG = -81.27432
CURRENT_ALT = 15.2

# Turn ON to simulate movement, OFF to stay fixed at CURRENT_LAT/LNG
SIMULATE_GPS = True

SIM_CENTER_LAT = CURRENT_LAT
SIM_CENTER_LNG = CURRENT_LNG
SIM_RADIUS = 0.00035         # ~30–40m
SIM_ANGULAR_SPEED = 0.10     # radians per telemetry request
_sim_angle = 0.0

telemetry_state = {
    "currentPosition": {"latitude": CURRENT_LAT, "longitude": CURRENT_LNG},
    "gpsPings": [],
}


def _simulate_position():
    global _sim_angle
    _sim_angle += SIM_ANGULAR_SPEED
    lat = SIM_CENTER_LAT + SIM_RADIUS * math.cos(_sim_angle)
    lng = SIM_CENTER_LNG + SIM_RADIUS * math.sin(_sim_angle)
    alt = CURRENT_ALT
    return lat, lng, alt


@app.route("/telemetry")
def telemetry():
    now = time.time()

    if SIMULATE_GPS:
        lat, lng, alt = _simulate_position()
    else:
        lat, lng, alt = float(CURRENT_LAT), float(CURRENT_LNG), float(CURRENT_ALT)

    telemetry_state["currentPosition"]["latitude"] = float(lat)
    telemetry_state["currentPosition"]["longitude"] = float(lng)

    telemetry_state["gpsPings"].append(
        {
            "id": f"ping-{int(now * 1000)}",
            "latitude": float(lat),
            "longitude": float(lng),
            "timestamp": now,
            "altitude": float(alt),
        }
    )
    telemetry_state["gpsPings"] = telemetry_state["gpsPings"][-50:]
    return jsonify(telemetry_state)


# =========================================================
# VIDEO (robust / lazy init)
# =========================================================
CAMERA_INDEX_CANDIDATES = [0, 1, 2]
FRAME_W, FRAME_H = 640, 480

cap = None
cap_lock = threading.Lock()


def _open_camera():
    """Try to open a camera if not already opened. Returns True/False."""
    global cap

    with cap_lock:
        if cap is not None and cap.isOpened():
            return True

        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
            cap = None

        for idx in CAMERA_INDEX_CANDIDATES:
            c = cv2.VideoCapture(idx)
            c.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
            c.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

            if c.isOpened():
                cap = c
                print(f"[video] Opened camera index {idx}")
                return True
            c.release()

        print("[video] Could not open any camera index:", CAMERA_INDEX_CANDIDATES)
        return False


def generate_frames():
    """MJPEG stream generator that never crashes Flask."""
    global cap  # IMPORTANT: we assign to cap below

    while True:
        try:
            if not _open_camera():
                time.sleep(1)
                continue

            with cap_lock:
                local_cap = cap

            if local_cap is None:
                time.sleep(0.2)
                continue

            success, frame = local_cap.read()
            if not success or frame is None:
                with cap_lock:
                    try:
                        if cap is not None:
                            cap.release()
                    except Exception:
                        pass
                    cap = None
                time.sleep(0.2)
                continue

            ret, buffer = cv2.imencode(".jpg", frame)
            if not ret:
                continue

            frame_bytes = buffer.tobytes()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )

        except Exception as e:
            print("[video] generate_frames error:", repr(e))
            time.sleep(0.5)
            continue


@app.route("/video")
def video():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/health")
def health():
    return "OK"


if __name__ == "__main__":
    try:
        print("[server] MBTILES_PATH =", MBTILES_PATH)
        print("[server] MBTiles exists:", os.path.exists(MBTILES_PATH))
        app.run(host="0.0.0.0", port=8000, debug=False, threaded=True)
    finally:
        with cap_lock:
            if cap is not None and cap.isOpened():
                cap.release()
