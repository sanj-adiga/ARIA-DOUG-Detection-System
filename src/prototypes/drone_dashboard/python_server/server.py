from flask import Flask, Response, jsonify, abort, request
from flask_cors import CORS
import sqlite3
import os
import time
import threading
import math

# Only needed if you want Pixhawk support
from pymavlink import mavutil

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
        con.close()
    except Exception as e:
        out["error"] = str(e)

    return jsonify(out)

# =========================================================
# TELEMETRY SETTINGS
# =========================================================
DEFAULT_LAT = 43.00896
DEFAULT_LNG = -81.27432
DEFAULT_ALT = 0

# If Pixhawk not connected, set this True to simulate movement + pings
SIMULATE_WHEN_DISCONNECTED = False

#MAVLINK_PORT = "/dev/ttyACM0" #raspberry pi port config
#windows port config
MAVLINK_PORT = "COM4"
MAVLINK_BAUD = 115200

SIM_CENTER_LAT = DEFAULT_LAT
SIM_CENTER_LNG = DEFAULT_LNG
SIM_RADIUS = 0.00035
SIM_ANGULAR_SPEED = 0.10
_sim_angle = 0.0

telemetry_state = {
    "source": "Source Not Found",  # "pixhawk" once real messages arrive
    "currentPosition": None,   # will become {"latitude": ..., "longitude": ...}
    "gpsPings": [],

    "altitude": None,
    "armed": None,

    "mode": None,          # e.g., "LOITER", "ALT_HOLD"
    "mode_id": None,       # numeric ArduPilot custom_mode
    "mission_current": None,  # current mission/waypoint index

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

# Shared MAVLink connection for telemetry + commands
mav_conn = None
mav_conn_lock = threading.Lock()

def get_mav():
    """Return active mavlink connection or None."""
    with mav_conn_lock:
        return mav_conn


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



def _simulate_position():
    global _sim_angle
    _sim_angle += SIM_ANGULAR_SPEED
    lat = SIM_CENTER_LAT + SIM_RADIUS * math.cos(_sim_angle)
    lng = SIM_CENTER_LNG + SIM_RADIUS * math.sin(_sim_angle)
    alt = DEFAULT_ALT
    return lat, lng, alt

def _copter_mode_string(mode_id: int) -> str:
    # ArduCopter flight modes (custom_mode)
    modes = {
        0: "STABILIZE",
        1: "ACRO",
        2: "ALT_HOLD",
        3: "AUTO",
        4: "GUIDED",
        5: "LOITER",
        6: "RTL",
        7: "CIRCLE",
        9: "LAND",
        11: "DRIFT",
        13: "SPORT",
        14: "FLIP",
        15: "AUTOTUNE",
        16: "POSHOLD",
        17: "BRAKE",
        18: "THROW",
        19: "AVOID_ADSB",
        20: "GUIDED_NOGPS",
        21: "SMART_RTL",
        22: "FLOWHOLD",
        23: "FOLLOW",
        24: "ZIGZAG",
        25: "SYSTEMID",
        26: "AUTOROTATE",
        27: "AUTO_RTL",
    }
    return modes.get(mode_id, f"UNKNOWN({mode_id})")


def _telemetry_thread():
    global mav_conn
    last_ping_push = 0.0

    while True:
        # Try Pixhawk first
        try:
            m = mavutil.mavlink_connection(MAVLINK_PORT, baud=MAVLINK_BAUD)
            m.wait_heartbeat(timeout=10)
            print(f"[mavlink] Connected on {MAVLINK_PORT} @ {MAVLINK_BAUD}")
            print(f"[mavlink] Heartbeat received: sys={m.target_system} comp={m.target_component}")
            # Make connection available to command endpoints
    
            with mav_conn_lock:
                mav_conn = m
            try:
                # Request all data streams at ~4 Hz (older but widely supported)
                m.mav.request_data_stream_send(
                    m.target_system,
                    m.target_component,
                    mavutil.mavlink.MAV_DATA_STREAM_ALL,
                    4,
                    1
                )
                print("[mavlink] Requested MAV_DATA_STREAM_ALL @ 4Hz")
            except Exception as e:
                print("[mavlink] request_data_stream failed:", repr(e))


            hb_time = time.time()
            with telemetry_lock:
                telemetry_state["link"]["connected"] = True
                telemetry_state["link"]["lastHeartbeat"] = hb_time
                telemetry_state["link"]["lastUpdate"] = hb_time
                telemetry_state["link"]["lastError"] = None
                telemetry_state["source"] = "pixhawk"

            while True:
                msg = m.recv_match(blocking=True, timeout=2)
                if msg is not None:
                    t = msg.get_type()
                    print("[mavlink] msg:", t)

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

                        # ArduPilot encodes flight mode in custom_mode
                        mode_id = int(getattr(msg, "custom_mode", -1))
                        telemetry_state["mode_id"] = mode_id if mode_id >= 0 else None
                        telemetry_state["mode"] = _copter_mode_string(mode_id) if mode_id >= 0 else None

                    elif t == "ATTITUDE":
                        telemetry_state["attitude"]["roll"] = float(msg.roll)
                        telemetry_state["attitude"]["pitch"] = float(msg.pitch)
                        telemetry_state["attitude"]["yaw"] = float(msg.yaw)

                    elif t == "MISSION_CURRENT":
                        # Current mission item (waypoint index)
                        telemetry_state["mission_current"] = int(msg.seq)    

                    elif t == "SYS_STATUS":
                        telemetry_state["battery"]["voltage"] = (
                            float(msg.voltage_battery) / 1000.0
                            if msg.voltage_battery is not None
                            else None
                        )
                        telemetry_state["battery"]["current"] = (
                            None if msg.current_battery == -1 else float(msg.current_battery) / 100.0
                        )

                    elif t == "GLOBAL_POSITION_INT":
                        lat = msg.lat / 1e7
                        lng = msg.lon / 1e7
                        alt = msg.relative_alt / 1000.0

                        if abs(lat) > 0.001 and abs(lng) > 0.001:
                            telemetry_state["source"] = "pixhawk"
                            telemetry_state["currentPosition"] = {"latitude": float(lat), "longitude": float(lng)}
                            telemetry_state["altitude"] = float(alt)

                            if now - last_ping_push >= 0.5:
                                _append_ping(lat, lng, alt, now)
                                last_ping_push = now

                    elif t == "GPS_RAW_INT":
                        telemetry_state["gps"]["fix_type"] = int(msg.fix_type)
                        telemetry_state["gps"]["satellites"] = int(msg.satellites_visible)

        except Exception as e:
            err = repr(e)
            with telemetry_lock:
                telemetry_state["link"]["connected"] = False
                telemetry_state["link"]["lastError"] = err
                telemetry_state["link"]["lastUpdate"] = time.time()

                # Ensure the UI always has *something* to plot
                telemetry_state["source"] = "Source Not Found"
                telemetry_state["link"]["connected"] = False
                telemetry_state["link"]["lastError"] = err
                telemetry_state["link"]["lastUpdate"] = time.time()

                # Clear shared connection on error/disconnect
                with mav_conn_lock:
                    mav_conn = None
            
            time.sleep(0.3)


@app.route("/telemetry")
def telemetry():
    with telemetry_lock:
        return jsonify(telemetry_state)


threading.Thread(target=_telemetry_thread, daemon=True).start()


@app.route("/health")
def health():
    return "OK"

@app.route("/command/arm", methods=["POST"])
def command_arm():
    m = get_mav()
    if m is None:
        return jsonify({"ok": False, "error": "No MAVLink connection"}), 503
    try:
        m.arducopter_arm()
        return jsonify({"ok": True, "message": "Arm command sent"})
    except Exception as e:
        return jsonify({"ok": False, "error": repr(e)}), 500


@app.route("/command/disarm", methods=["POST"])
def command_disarm():
    m = get_mav()
    if m is None:
        return jsonify({"ok": False, "error": "No MAVLink connection"}), 503
    try:
        m.arducopter_disarm()
        return jsonify({"ok": True, "message": "Disarm command sent"})
    except Exception as e:
        return jsonify({"ok": False, "error": repr(e)}), 500


@app.route("/command/mode", methods=["POST"])
def command_mode():
    m = get_mav()
    if m is None:
        return jsonify({"ok": False, "error": "No MAVLink connection"}), 503

    body = request.get_json(silent=True) or {}
    mode = (body.get("mode") or "").upper().strip()

    try:
        mapping = m.mode_mapping() or {}
        if mode not in mapping:
            return jsonify({
                "ok": False,
                "error": f"Unknown mode '{mode}'",
                "known_modes": sorted(list(mapping.keys()))
            }), 400

        mode_id = mapping[mode]
        m.mav.set_mode_send(
            m.target_system,
            mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
            mode_id
        )
        return jsonify({"ok": True, "message": f"Mode command sent: {mode}", "mode_id": int(mode_id)})
    except Exception as e:
        return jsonify({"ok": False, "error": repr(e)}), 500


@app.route("/command/land", methods=["POST"])
def command_land():
    # LAND is just a mode change on ArduCopter
    request.json = {"mode": "LAND"}
    return command_mode()


@app.route("/command/rtl", methods=["POST"])
def command_rtl():
    request.json = {"mode": "RTL"}
    return command_mode()



if __name__ == "__main__":
    print("[server] MBTILES_PATH =", MBTILES_PATH)
    print("[server] MBTiles exists:", os.path.exists(MBTILES_PATH))
    print("[server] MAVLink port =", MAVLINK_PORT)
    app.run(host="0.0.0.0", port=8000, debug=False, threaded=True)
