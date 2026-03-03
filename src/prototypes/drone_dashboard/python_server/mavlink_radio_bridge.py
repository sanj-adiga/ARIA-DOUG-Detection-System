import time
import threading
from typing import Optional, Dict, Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from serial.tools import list_ports
from pymavlink import mavutil
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8080",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Timeout setting for the radio link (heartbeat freshness)
HEARTBEAT_TIMEOUT_SEC = 3.0

# -----------------------------
# Data models for requests
# -----------------------------
class ConnectReq(BaseModel):
    path: str
    baud: int = 57600


class ModeReq(BaseModel):
    mode: str


class TakeoffReq(BaseModel):
    alt: float = 2.0


# -----------------------------
# Shared state (telemetry cache)
# -----------------------------
state_lock = threading.Lock()

telemetry: Dict[str, Any] = {
    "altitude": None,
    "armed": None,
    "mission_current": None,
    "mode": None,
    "mode_id": None,
    "attitude": {"pitch": None, "roll": None, "yaw": None},
    "battery": {"current": None, "voltage": None},
    "currentPosition": None,
    "gps": {"fix_type": None, "satellites": None},
    "link": {
        "serialOpen": False,        # COM port open
        "connected": False,         # heartbeat fresh
        "port": None,
        "baud": None,
        "lastError": None,
        "lastHeartbeat": None,
        "lastHeartbeatAgeSec": None,
        "lastUpdate": None,
        "radio": {                  # optional (RADIO_STATUS)
            "rssi": None,
            "remrssi": None,
            "noise": None,
            "remnoise": None,
            "rxerrors": None,
            "fixed": None,
            "txbuf": None,
        },
    },
    "source": "sik-radio",
    "gpsPings": [],
    "msgCounts": {},
    # New: see whether MAV_CMD_SET_MESSAGE_INTERVAL (and others) were accepted/denied
    "lastAck": None,
}

mav: Optional[mavutil.mavfile] = None
reader_thread: Optional[threading.Thread] = None
watchdog_thread: Optional[threading.Thread] = None
stop_event = threading.Event()

# Track target ids
target_system: Optional[int] = None
target_component: Optional[int] = None

# Prevent command ACK waits from fighting the reader thread for recv_match()
mav_io_lock = threading.Lock()


# -----------------------------
# Helpers
# -----------------------------
def now_unix() -> float:
    return time.time()


def ack_result_name(result: int) -> str:
    # MAV_RESULT enum
    mapping = {
        0: "ACCEPTED",
        1: "TEMPORARILY_REJECTED",
        2: "DENIED",
        3: "UNSUPPORTED",
        4: "FAILED",
        5: "IN_PROGRESS",
        6: "CANCELLED",
    }
    return mapping.get(result, f"UNKNOWN({result})")


def set_serial_open(
    is_open: bool,
    port: Optional[str] = None,
    baud: Optional[int] = None,
    err: Optional[str] = None,
):
    with state_lock:
        telemetry["link"]["serialOpen"] = is_open
        telemetry["link"]["port"] = port
        telemetry["link"]["baud"] = baud
        telemetry["link"]["lastError"] = err
        telemetry["link"]["lastUpdate"] = now_unix()


def update_connected_from_heartbeat():
    """Recompute connected based on lastHeartbeat freshness."""
    t = now_unix()
    with state_lock:
        hb = telemetry["link"]["lastHeartbeat"]
        if hb is None:
            telemetry["link"]["connected"] = False
            telemetry["link"]["lastHeartbeatAgeSec"] = None
        else:
            age = t - hb
            telemetry["link"]["lastHeartbeatAgeSec"] = age
            telemetry["link"]["connected"] = (age <= HEARTBEAT_TIMEOUT_SEC)


def push_gps_ping(lat: float, lon: float, alt_m: Optional[float]):
    # Keep a short history
    with state_lock:
        telemetry["gpsPings"].append({
            "id": f"gps-{int(now_unix()*1000)}",
            "latitude": lat,
            "longitude": lon,
            "timestamp": int(now_unix()),  # seconds since epoch
            "altitude": alt_m,
        })
        telemetry["gpsPings"] = telemetry["gpsPings"][-50:]  # last 50 pings


def link_watchdog_loop():
    while not stop_event.is_set():
        update_connected_from_heartbeat()
        time.sleep(0.5)


def ensure_connected():
    if mav is None or not telemetry["link"]["connected"]:
        raise HTTPException(status_code=409, detail="Not connected to radio/Pixhawk. Connect first.")


def request_message_interval(msg_id: int, rate_hz: float):
    """
    Ask the autopilot to send a MAVLink message at a given rate (Hz).
    Uses MAV_CMD_SET_MESSAGE_INTERVAL.
    Call this AFTER first heartbeat (when target_system/component are known).
    """
    if mav is None or target_system is None or target_component is None:
        raise RuntimeError("Cannot request message interval yet (no MAVLink target IDs). Wait for heartbeat first.")

    interval_us = int(1_000_000 / rate_hz) if rate_hz > 0 else -1

    mav.mav.command_long_send(
        target_system,
        target_component,
        mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
        0,
        float(msg_id),        # param1 = message id
        float(interval_us),   # param2 = interval in microseconds
        0, 0, 0, 0, 0
    )


def request_data_stream(stream_id: int, rate_hz: int, start_stop: int = 1):
    """
    Legacy stream request used heavily by ArduPilot.
    stream_id: MAV_DATA_STREAM_*
    """
    if mav is None or target_system is None or target_component is None:
        raise RuntimeError("Cannot request data stream yet (no MAVLink target IDs). Wait for heartbeat first.")

    mav.mav.request_data_stream_send(
        target_system,
        target_component,
        int(stream_id),
        int(rate_hz),
        int(start_stop),
    )


def mav_reader_loop():
    global mav, target_system, target_component
    try:
        # Wait for first heartbeat so we know target IDs
        hb = mav.wait_heartbeat(timeout=10)
        if not hb:
            raise RuntimeError("No heartbeat received (check baud/port and that Pixhawk is powered)")

        target_system = mav.target_system
        target_component = mav.target_component

        # Mark first heartbeat time FIRST
        t0 = now_unix()
        with state_lock:
            telemetry["link"]["lastHeartbeat"] = t0
            telemetry["link"]["lastUpdate"] = t0
        update_connected_from_heartbeat()

        # Request telemetry streams (Mission Planner-like)
        # We do BOTH:
        # - MAV_CMD_SET_MESSAGE_INTERVAL (modern)
        # - REQUEST_DATA_STREAM (legacy ArduPilot)
        try:
            with mav_io_lock:
                # Per-message intervals
                request_message_interval(mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE, 10)             # 10 Hz
                request_message_interval(mavutil.mavlink.MAVLINK_MSG_ID_SYS_STATUS, 1)           # 1 Hz
                request_message_interval(mavutil.mavlink.MAVLINK_MSG_ID_GPS_RAW_INT, 2)          # 2 Hz
                request_message_interval(mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, 5)  # 5 Hz
                request_message_interval(mavutil.mavlink.MAVLINK_MSG_ID_MISSION_CURRENT, 1)      # 1 Hz
                request_message_interval(mavutil.mavlink.MAVLINK_MSG_ID_VFR_HUD, 2)              # 2 Hz (alt fallback)

                # Legacy stream requests (often required on ArduPilot)
                request_data_stream(mavutil.mavlink.MAV_DATA_STREAM_RAW_SENSORS, 2)
                request_data_stream(mavutil.mavlink.MAV_DATA_STREAM_EXTENDED_STATUS, 2)
                request_data_stream(mavutil.mavlink.MAV_DATA_STREAM_RC_CHANNELS, 2)
                request_data_stream(mavutil.mavlink.MAV_DATA_STREAM_POSITION, 5)
                request_data_stream(mavutil.mavlink.MAV_DATA_STREAM_EXTRA1, 10)  # attitude, etc.
                request_data_stream(mavutil.mavlink.MAV_DATA_STREAM_EXTRA2, 2)
                request_data_stream(mavutil.mavlink.MAV_DATA_STREAM_EXTRA3, 2)

        except Exception as e:
            with state_lock:
                telemetry["link"]["lastError"] = f"Failed to request streams: {e}"

        # Main read loop
        while not stop_event.is_set():
            with mav_io_lock:
                msg = mav.recv_match(blocking=True, timeout=1)
            if msg is None:
                continue

            mtype = msg.get_type()
            t = now_unix()

            # Debugging: count message types
            with state_lock:
                telemetry.setdefault("msgCounts", {})
                telemetry["msgCounts"][mtype] = telemetry["msgCounts"].get(mtype, 0) + 1
                telemetry["link"]["lastUpdate"] = t

            if mtype == "BAD_DATA":
                continue

            if mtype == "HEARTBEAT":
                try:
                    armed = (msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED) != 0
                    mode_str = mavutil.mode_string_v10(msg)
                    mode_id = int(msg.custom_mode)
                except Exception as e:
                    with state_lock:
                        telemetry["link"]["lastError"] = f"HEARTBEAT parse error: {e}"
                    continue

                with state_lock:
                    telemetry["link"]["lastHeartbeat"] = t
                    telemetry["armed"] = armed
                    telemetry["mode"] = mode_str
                    telemetry["mode_id"] = mode_id

                update_connected_from_heartbeat()

            elif mtype == "COMMAND_ACK":
                # Log last ACK so we can see if message interval requests were denied/unsupported
                try:
                    with state_lock:
                        telemetry["lastAck"] = {
                            "command": int(msg.command),
                            "result": int(msg.result),
                            "result_name": ack_result_name(int(msg.result)),
                            "timestamp": now_unix(),
                        }
                except Exception:
                    pass

            elif mtype == "ATTITUDE":
                with state_lock:
                    telemetry["attitude"]["roll"] = float(msg.roll)
                    telemetry["attitude"]["pitch"] = float(msg.pitch)
                    telemetry["attitude"]["yaw"] = float(msg.yaw)

            elif mtype == "GPS_RAW_INT":
                with state_lock:
                    telemetry["gps"]["fix_type"] = int(msg.fix_type)
                    telemetry["gps"]["satellites"] = int(msg.satellites_visible)

            elif mtype == "GLOBAL_POSITION_INT":
                lat = msg.lat / 1e7
                lon = msg.lon / 1e7
                rel_alt_m = (msg.relative_alt / 1000.0) if hasattr(msg, "relative_alt") else None
                msl_alt_m = (msg.alt / 1000.0) if hasattr(msg, "alt") else None
                alt_m = rel_alt_m if rel_alt_m is not None else msl_alt_m

                with state_lock:
                    telemetry["currentPosition"] = {"latitude": lat, "longitude": lon}
                    telemetry["altitude"] = alt_m
                push_gps_ping(lat, lon, alt_m)

            elif mtype == "VFR_HUD":
                # Baro-based altitude fallback
                with state_lock:
                    telemetry["altitude"] = float(msg.alt)

            elif mtype == "SYS_STATUS":
                v = (msg.voltage_battery / 1000.0) if msg.voltage_battery is not None and msg.voltage_battery != 0xFFFF else None
                c = (msg.current_battery / 100.0) if msg.current_battery is not None and msg.current_battery != -1 else None
                with state_lock:
                    telemetry["battery"]["voltage"] = v
                    telemetry["battery"]["current"] = c

            elif mtype == "BATTERY_STATUS":
                # Some builds use BATTERY_STATUS instead of SYS_STATUS for voltage/current
                try:
                    v = None
                    if hasattr(msg, "voltages") and msg.voltages and msg.voltages[0] != 0xFFFF:
                        v = (msg.voltages[0] / 1000.0)
                    c = (msg.current_battery / 100.0) if hasattr(msg, "current_battery") and msg.current_battery != -1 else None

                    with state_lock:
                        if v is not None:
                            telemetry["battery"]["voltage"] = v
                        if c is not None:
                            telemetry["battery"]["current"] = c
                except Exception:
                    pass

            elif mtype == "MISSION_CURRENT":
                with state_lock:
                    telemetry["mission_current"] = int(msg.seq)

            elif mtype == "RADIO_STATUS":
                with state_lock:
                    telemetry["link"]["radio"]["rssi"] = int(msg.rssi)
                    telemetry["link"]["radio"]["remrssi"] = int(msg.remrssi)
                    telemetry["link"]["radio"]["noise"] = int(msg.noise)
                    telemetry["link"]["radio"]["remnoise"] = int(msg.remnoise)
                    telemetry["link"]["radio"]["rxerrors"] = int(msg.rxerrors)
                    telemetry["link"]["radio"]["fixed"] = int(msg.fixed)
                    telemetry["link"]["radio"]["txbuf"] = int(msg.txbuf)

    except Exception as e:
        with state_lock:
            telemetry["link"]["lastError"] = str(e)
            telemetry["link"]["lastUpdate"] = now_unix()
        update_connected_from_heartbeat()
    finally:
        with state_lock:
            telemetry["link"]["lastUpdate"] = now_unix()
        update_connected_from_heartbeat()


def send_command_long(cmd: int, p1=0, p2=0, p3=0, p4=0, p5=0, p6=0, p7=0, timeout=3.0):
    ensure_connected()
    mav.mav.command_long_send(
        target_system, target_component,
        cmd, 0,
        float(p1), float(p2), float(p3), float(p4), float(p5), float(p6), float(p7)
    )

    # Wait for ACK (best effort). Uses mav_io_lock so it doesn't race the reader thread.
    t0 = time.time()
    while time.time() - t0 < timeout:
        with mav_io_lock:
            ack = mav.recv_match(type="COMMAND_ACK", blocking=True, timeout=0.5)
        if ack is None:
            continue
        if int(ack.command) == int(cmd):
            return int(ack.result)
    return None


# -----------------------------
# NEW: robust mode set (matches your Flask/RPi implementation)
# -----------------------------
def set_copter_mode(mode: str, confirm_timeout_sec: float = 2.0) -> Dict[str, Any]:
    ensure_connected()
    mode = (mode or "").upper().strip()

    mapping = mav.mode_mapping() or {}
    if mode not in mapping:
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Unknown mode '{mode}'",
                "known_modes": sorted(list(mapping.keys()))
            }
        )

    mode_id = int(mapping[mode])

    # Correct ArduPilot mode set call:
    with mav_io_lock:
        mav.mav.set_mode_send(
            target_system,
            mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
            mode_id
        )

        # Optional: confirm by observing HEARTBEAT mode string flip
        t0 = time.time()
        while time.time() - t0 < confirm_timeout_sec:
            hb = mav.recv_match(type="HEARTBEAT", blocking=True, timeout=0.3)
            if hb:
                try:
                    cur_mode = mavutil.mode_string_v10(hb)
                    if cur_mode and cur_mode.upper() == mode:
                        return {"ok": True, "mode": mode, "mode_id": mode_id, "confirmed": True}
                except Exception:
                    pass

    return {"ok": True, "mode": mode, "mode_id": mode_id, "confirmed": False}


# -----------------------------
# API endpoints
# -----------------------------
@app.get("/ports")
def get_ports():
    ports = []
    for p in list_ports.comports():
        ports.append({
            "path": p.device,
            "manufacturer": p.manufacturer,
            "serialNumber": p.serial_number,
            "vendorId": p.vid,
            "productId": p.pid,
        })
    return ports


@app.post("/connect")
def connect(req: ConnectReq):
    global mav, reader_thread, watchdog_thread

    if telemetry["link"]["serialOpen"]:
        return {"ok": True, "alreadyConnected": True}

    stop_event.clear()

    try:
        mav = mavutil.mavlink_connection(req.path, baud=req.baud)
        set_serial_open(True, port=req.path, baud=req.baud, err=None)

        with state_lock:
            telemetry["link"]["lastError"] = None
            telemetry["link"]["lastHeartbeat"] = None
            telemetry["link"]["lastHeartbeatAgeSec"] = None
            telemetry["link"]["connected"] = False
            telemetry["msgCounts"] = {}
            telemetry["lastAck"] = None

        reader_thread = threading.Thread(target=mav_reader_loop, daemon=True)
        reader_thread.start()

        watchdog_thread = threading.Thread(target=link_watchdog_loop, daemon=True)
        watchdog_thread.start()

        # Wait briefly for heartbeat to confirm Pixhawk is actually reachable
        t0 = time.time()
        while time.time() - t0 < 10.0:
            with state_lock:
                hb = telemetry["link"]["lastHeartbeat"]
            if hb is not None:
                update_connected_from_heartbeat()
                return {"ok": True, "heartbeat": True}
            time.sleep(0.1)

        with state_lock:
            telemetry["link"]["lastError"] = "No MAVLink heartbeat received."
        disconnect()
        raise HTTPException(
            status_code=504,
            detail="No MAVLink heartbeat received. Check Pixhawk power, radio wiring, and baud rate."
        )

    except HTTPException:
        raise
    except Exception as e:
        set_serial_open(False, port=None, baud=None, err=str(e))
        mav = None
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/disconnect")
def disconnect():
    global mav
    stop_event.set()

    try:
        if mav:
            try:
                mav.close()
            except Exception:
                pass
        mav = None
    finally:
        with state_lock:
            telemetry["link"]["serialOpen"] = False
            telemetry["link"]["connected"] = False
            telemetry["link"]["port"] = None
            telemetry["link"]["baud"] = None
            telemetry["link"]["lastHeartbeat"] = None
            telemetry["link"]["lastHeartbeatAgeSec"] = None
            telemetry["link"]["lastUpdate"] = now_unix()
        # keep lastError as-is

    return {"ok": True}


@app.get("/telemetry")
def get_telemetry():
    with state_lock:
        return telemetry


@app.post("/command/arm")
def arm():
    res = send_command_long(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, p1=1)
    return {"ok": True, "ack": res}


@app.post("/command/disarm")
def disarm():
    res = send_command_long(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, p1=0)
    return {"ok": True, "ack": res}


@app.post("/command/mode")
def set_mode(req: ModeReq):
    # Use robust mode setter (matches your Flask/RPi implementation + optional confirmation)
    return set_copter_mode(req.mode)


@app.post("/command/takeoff")
def takeoff(req: TakeoffReq):
    res = send_command_long(mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, p7=req.alt)
    return {"ok": True, "ack": res}


@app.post("/command/land")
def land():
    res = send_command_long(mavutil.mavlink.MAV_CMD_NAV_LAND)
    return {"ok": True, "ack": res}


@app.post("/command/rtl")
def rtl():
    # Keep for backward compatibility; but route through set_copter_mode for consistency
    return set_copter_mode("RTL")


@app.get("/status")
def status():
    with state_lock:
        return telemetry["link"]


@app.get("/modes")
def list_modes():
    if mav is None:
        return {"ok": True, "modes": []}
    try:
        return {"ok": True, "modes": sorted(list((mav.mode_mapping() or {}).keys()))}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))