from flask import Flask, Response, jsonify, abort
from flask_cors import CORS
import cv2
import time
import sqlite3
import math
import os
import threading
from pymavlink import mavutil
from picamera2 import Picamera2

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
MBTILES_ASSUME_TMS = True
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

    tile_y = (2**z - 1) - y if MBTILES_ASSUME_TMS else y

    cache_key = (z, x, y, MBTILES_ASSUME_TMS)
    cached = _tile_cache_get(cache_key)
    if cached is not None:
        return cached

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
# TELEMETRY SETTINGS (Pixhawk via USB MAVLink)
# =========================================================
CURRENT_LAT = 43.00896
CURRENT_LNG = -81.27432
CURRENT_ALT = 15.2

SIMULATE_GPS = False

MAVLINK_PORT = "/dev/ttyACM0"
MAVLINK_BAUD = 115200

SIM_CENTER_LAT = CURRENT_LAT
SIM_CENTER_LNG = CURRENT_LNG
SIM_RADIUS = 0.00035
SIM_ANGULAR_SPEED = 0.10
_sim_angle = 0.0

telemetry_state = {
    "source": "default",
    "currentPosition": {"latitude": CURRENT_LAT, "longitude": CURRENT_LNG},
    "gpsPings": [],
    "altitude": CURRENT_ALT,
    "armed": None,
    "battery": {"voltage": None, "current": None},
    "attitude": {"roll": None, "pitch": None, "yaw": None},
    "gps": {"fix_type": None, "satellites": None},
    "link": {
        "connected": False,
        "lastHeartbeat": None,
        "lastUpdate": None,
        "lastError": None,
    },
}

telemetry_lock = threading.Lock()


def _simulate_position():
    global _sim_angle
    _sim_angle += SIM_ANGULAR_SPEED
    lat = SIM_CENTER_LAT + SIM_RADIUS * math.cos(_sim_angle)
    lng = SIM_CENTER_LNG + SIM_RADIUS * math.sin(_sim_angle)
    alt = CURRENT_ALT
    return lat, lng, alt


def _append_ping(lat, lng, alt, ts):
    ping = {
        "id": f"ping-{int(ts * 1000)}",
        "latitude": float(lat),
        "longitude": float(lng),
        "timestamp": float(ts),
        "altitude": float(alt) if alt is not None else None,
    }
    telemetry_state["gpsPings"].append(ping)
    telemetry_state["gpsPings"] = telemetry_state["gpsPings"][-50:]


def _telemetry_thread():
    last_ping_push = 0.0

    while True:
        if SIMULATE_GPS:
            now = time.time()
            lat, lng, alt = _simulate_position()
            with telemetry_lock:
                telemetry_state["source"] = "sim"
                telemetry_state["currentPosition"]["latitude"] = float(lat)
                telemetry_state["currentPosition"]["longitude"] = float(lng)
                telemetry_state["altitude"] = float(alt)
                telemetry_state["link"]["connected"] = False
                telemetry_state["link"]["lastUpdate"] = now

                if now - last_ping_push >= 0.5:
                    _append_ping(lat, lng, alt, now)
                    last_ping_push = now

            time.sleep(0.1)
            continue

        try:
            m = mavutil.mavlink_connection(MAVLINK_PORT, baud=MAVLINK_BAUD)
            m.wait_heartbeat(timeout=15)
            hb_time = time.time()

            with telemetry_lock:
                telemetry_state["link"]["connected"] = True
                telemetry_state["link"]["lastHeartbeat"] = hb_time
                telemetry_state["link"]["lastUpdate"] = hb_time
                telemetry_state["link"]["lastError"] = None

            while True:
                msg = m.recv_match(blocking=True, timeout=2)
                now = time.time()

                if msg is None:
                    with telemetry_lock:
                        telemetry_state["link"]["lastUpdate"] = now
                    continue

                t = msg.get_type()

                with telemetry_lock:
                    telemetry_state["link"]["connected"] = True
                    telemetry_state["link"]["lastUpdate"] = now

                    if t == "HEARTBEAT":
                        telemetry_state["link"]["lastHeartbeat"] = now
                        telemetry_state["armed"] = bool(
                            msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
                        )

                    elif t == "ATTITUDE":
                        telemetry_state["attitude"]["roll"] = float(msg.roll)
                        telemetry_state["attitude"]["pitch"] = float(msg.pitch)
                        telemetry_state["attitude"]["yaw"] = float(msg.yaw)

                    elif t == "SYS_STATUS":
                        telemetry_state["battery"]["voltage"] = (
                            float(msg.voltage_battery) / 1000.0
                            if msg.voltage_battery is not None
                            else None
                        )
                        telemetry_state["battery"]["current"] = (
                            None
                            if msg.current_battery == -1
                            else float(msg.current_battery) / 100.0
                        )

                    elif t == "GLOBAL_POSITION_INT":
                        lat = msg.lat / 1e7
                        lng = msg.lon / 1e7
                        alt = msg.relative_alt / 1000.0

                        if abs(lat) > 0.001 and abs(lng) > 0.001:
                            telemetry_state["source"] = "pixhawk"
                            telemetry_state["currentPosition"]["latitude"] = float(lat)
                            telemetry_state["currentPosition"]["longitude"] = float(lng)
                            telemetry_state["altitude"] = float(alt)

                            if now - last_ping_push >= 0.5:
                                _append_ping(lat, lng, alt, now)
                                last_ping_push = now

                    elif t == "GPS_RAW_INT":
                        telemetry_state["gps"]["fix_type"] = int(msg.fix_type)
                        telemetry_state["gps"]["satellites"] = int(
                            msg.satellites_visible
                        )

                        if msg.fix_type >= 2:
                            lat = msg.lat / 1e7
                            lng = msg.lon / 1e7
                            alt = msg.alt / 1000.0

                            telemetry_state["source"] = "pixhawk"
                            telemetry_state["currentPosition"]["latitude"] = float(lat)
                            telemetry_state["currentPosition"]["longitude"] = float(lng)
                            telemetry_state["altitude"] = float(alt)

                            if now - last_ping_push >= 0.5:
                                _append_ping(lat, lng, alt, now)
                                last_ping_push = now

        except Exception as e:
            err = repr(e)
            print("[telemetry] MAVLink error:", err)
            with telemetry_lock:
                telemetry_state["link"]["connected"] = False
                telemetry_state["link"]["lastError"] = err
                telemetry_state["link"]["lastUpdate"] = time.time()
            time.sleep(1.0)


@app.route("/telemetry")
def telemetry():
    with telemetry_lock:
        return jsonify(telemetry_state)


threading.Thread(target=_telemetry_thread, daemon=True).start()


# =========================================================
# VIDEO (Picamera2 / libcamera)
# =========================================================
FRAME_W, FRAME_H = 640, 480

picam2 = Picamera2()
video_config = picam2.create_video_configuration(
    main={"size": (FRAME_W, FRAME_H), "format": "BGR888"}
)
picam2.configure(video_config)
picam2.start()

camera_lock = threading.Lock()


def generate_frames():
    while True:
        try:
            with camera_lock:
                frame = picam2.capture_array()

            ret, buffer = cv2.imencode(".jpg", frame)
            if not ret:
                continue

            frame_bytes = buffer.tobytes()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )

            time.sleep(0.03)  # ~30 FPS

        except Exception as e:
            print("[video] error:", repr(e))
            time.sleep(0.5)


@app.route("/video")
def video():
    headers = {
        "Cache-Control": "no-cache, no-store, must-revalidate",
        "Pragma": "no-cache",
        "Expires": "0",
        "X-Accel-Buffering": "no",
    }
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers=headers,
    )


@app.route("/health")
def health():
    return "OK"


if __name__ == "__main__":
    try:
        print("[server] MBTILES_PATH =", MBTILES_PATH)
        print("[server] MBTiles exists:", os.path.exists(MBTILES_PATH))
        print("[server] MAVLink port =", MAVLINK_PORT)
        app.run(host="0.0.0.0", port=8000, debug=False, threaded=True)
    finally:
        try:
            picam2.stop()
        except Exception:
            pass
