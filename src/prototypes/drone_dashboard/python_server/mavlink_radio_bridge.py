import time
import threading
from typing import Optional, Dict, Any, List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from serial.tools import list_ports
from pymavlink import mavutil
from fastapi.middleware.cors import CORSMiddleware

# map stuff
import os
import sqlite3
from fastapi.responses import Response, FileResponse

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

# map tile paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MBTILES_PATH = os.path.join(BASE_DIR, "offline.mbtiles")
MBTILES_ASSUME_TMS = True  # flip to False if tiles look upside down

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
# Mission upload models (match your MissionConfigurator payload)
# -----------------------------
class MissionWp(BaseModel):
    seq: int
    lat: float
    lon: float
    alt: float
    hold: float = 0
    acceptanceRadius: float = 0
    speed: float = 0  # currently not applied
    type: str = "waypoint"  # "waypoint", "takeoff", or "land"


class MissionUploadReq(BaseModel):
    frame: str = "GLOBAL_RELATIVE_ALT"
    defaultAlt: float = 10
    waypoints: List[MissionWp]


# -----------------------------
# Optional fake GPS override (set via env vars)
# -----------------------------
_FAKE_GPS_LAT = float(os.environ["FAKE_GPS_LAT"]) if os.environ.get("FAKE_GPS_LAT") else None
_FAKE_GPS_LON = float(os.environ["FAKE_GPS_LON"]) if os.environ.get("FAKE_GPS_LON") else None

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
    "currentPosition": (
        {"latitude": _FAKE_GPS_LAT, "longitude": _FAKE_GPS_LON}
        if _FAKE_GPS_LAT is not None and _FAKE_GPS_LON is not None
        else None
    ),
    "gps": {"fix_type": None, "satellites": None},
    "link": {
        "serialOpen": False,  # COM port open
        "connected": False,  # heartbeat fresh
        "port": None,
        "baud": None,
        "lastError": None,
        "lastHeartbeat": None,
        "lastHeartbeatAgeSec": None,
        "lastUpdate": None,
        "radio": {  # optional (RADIO_STATUS)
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
    t = now_unix()
    with state_lock:
        hb = telemetry["link"]["lastHeartbeat"]
        if hb is None:
            telemetry["link"]["connected"] = False
            telemetry["link"]["lastHeartbeatAgeSec"] = None
        else:
            age = t - hb
            telemetry["link"]["lastHeartbeatAgeSec"] = age
            telemetry["link"]["connected"] = age <= HEARTBEAT_TIMEOUT_SEC


def push_gps_ping(lat: float, lon: float, alt_m: Optional[float]):
    with state_lock:
        telemetry["gpsPings"].append(
            {
                "id": f"gps-{int(now_unix()*1000)}",
                "latitude": lat,
                "longitude": lon,
                "timestamp": int(now_unix()),
                "altitude": alt_m,
            }
        )
        telemetry["gpsPings"] = telemetry["gpsPings"][-50:]


def link_watchdog_loop():
    while not stop_event.is_set():
        update_connected_from_heartbeat()
        time.sleep(0.5)


def ensure_connected():
    if mav is None or not telemetry["link"]["connected"]:
        raise HTTPException(
            status_code=409, detail="Not connected to radio/Pixhawk. Connect first."
        )


def request_message_interval(msg_id: int, rate_hz: float):
    if mav is None or target_system is None or target_component is None:
        raise RuntimeError(
            "Cannot request message interval yet (no MAVLink target IDs). Wait for heartbeat first."
        )

    interval_us = int(1_000_000 / rate_hz) if rate_hz > 0 else -1

    mav.mav.command_long_send(
        target_system,
        target_component,
        mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
        0,
        float(msg_id),
        float(interval_us),
        0,
        0,
        0,
        0,
        0,
    )


def request_data_stream(stream_id: int, rate_hz: int, start_stop: int = 1):
    if mav is None or target_system is None or target_component is None:
        raise RuntimeError(
            "Cannot request data stream yet (no MAVLink target IDs). Wait for heartbeat first."
        )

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
        hb = mav.wait_heartbeat(timeout=10)
        if not hb:
            raise RuntimeError(
                "No heartbeat received (check baud/port and that Pixhawk is powered)"
            )

        target_system = mav.target_system
        target_component = mav.target_component

        t0 = now_unix()
        with state_lock:
            telemetry["link"]["lastHeartbeat"] = t0
            telemetry["link"]["lastUpdate"] = t0
        update_connected_from_heartbeat()

        try:
            with mav_io_lock:
                request_message_interval(mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE, 10)
                request_message_interval(mavutil.mavlink.MAVLINK_MSG_ID_SYS_STATUS, 1)
                request_message_interval(mavutil.mavlink.MAVLINK_MSG_ID_GPS_RAW_INT, 2)
                request_message_interval(
                    mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, 5
                )
                request_message_interval(
                    mavutil.mavlink.MAVLINK_MSG_ID_MISSION_CURRENT, 1
                )
                request_message_interval(mavutil.mavlink.MAVLINK_MSG_ID_VFR_HUD, 2)

                request_data_stream(mavutil.mavlink.MAV_DATA_STREAM_RAW_SENSORS, 2)
                request_data_stream(mavutil.mavlink.MAV_DATA_STREAM_EXTENDED_STATUS, 2)
                request_data_stream(mavutil.mavlink.MAV_DATA_STREAM_RC_CHANNELS, 2)
                request_data_stream(mavutil.mavlink.MAV_DATA_STREAM_POSITION, 5)
                request_data_stream(mavutil.mavlink.MAV_DATA_STREAM_EXTRA1, 10)
                request_data_stream(mavutil.mavlink.MAV_DATA_STREAM_EXTRA2, 2)
                request_data_stream(mavutil.mavlink.MAV_DATA_STREAM_EXTRA3, 2)

        except Exception as e:
            with state_lock:
                telemetry["link"]["lastError"] = f"Failed to request streams: {e}"

        while not stop_event.is_set():
            with mav_io_lock:
                msg = mav.recv_match(blocking=True, timeout=1)
            if msg is None:
                continue

            mtype = msg.get_type()
            t = now_unix()

            with state_lock:
                telemetry.setdefault("msgCounts", {})
                telemetry["msgCounts"][mtype] = telemetry["msgCounts"].get(mtype, 0) + 1
                telemetry["link"]["lastUpdate"] = t

            if mtype == "BAD_DATA":
                continue

            if mtype == "HEARTBEAT":
                try:
                    armed = (
                        msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
                    ) != 0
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
                if _FAKE_GPS_LAT is not None and _FAKE_GPS_LON is not None:
                    lat = _FAKE_GPS_LAT
                    lon = _FAKE_GPS_LON
                rel_alt_m = (
                    (msg.relative_alt / 1000.0)
                    if hasattr(msg, "relative_alt")
                    else None
                )
                msl_alt_m = (msg.alt / 1000.0) if hasattr(msg, "alt") else None
                alt_m = rel_alt_m if rel_alt_m is not None else msl_alt_m

                with state_lock:
                    telemetry["currentPosition"] = {"latitude": lat, "longitude": lon}
                    telemetry["altitude"] = alt_m
                push_gps_ping(lat, lon, alt_m)

            elif mtype == "VFR_HUD":
                with state_lock:
                    telemetry["altitude"] = float(msg.alt)

            elif mtype == "SYS_STATUS":
                v = (
                    (msg.voltage_battery / 1000.0)
                    if msg.voltage_battery is not None and msg.voltage_battery != 0xFFFF
                    else None
                )
                c = (
                    (msg.current_battery / 100.0)
                    if msg.current_battery is not None and msg.current_battery != -1
                    else None
                )
                with state_lock:
                    telemetry["battery"]["voltage"] = v
                    telemetry["battery"]["current"] = c

            elif mtype == "BATTERY_STATUS":
                try:
                    v = None
                    if (
                        hasattr(msg, "voltages")
                        and msg.voltages
                        and msg.voltages[0] != 0xFFFF
                    ):
                        v = msg.voltages[0] / 1000.0
                    c = (
                        (msg.current_battery / 100.0)
                        if hasattr(msg, "current_battery") and msg.current_battery != -1
                        else None
                    )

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
        target_system,
        target_component,
        cmd,
        0,
        float(p1),
        float(p2),
        float(p3),
        float(p4),
        float(p5),
        float(p6),
        float(p7),
    )

    t0 = time.time()
    while time.time() - t0 < timeout:
        with mav_io_lock:
            ack = mav.recv_match(type="COMMAND_ACK", blocking=True, timeout=0.5)
        if ack is None:
            continue
        if int(ack.command) == int(cmd):
            return int(ack.result)
    return None


def set_copter_mode(mode: str, confirm_timeout_sec: float = 2.0) -> Dict[str, Any]:
    ensure_connected()
    mode = (mode or "").upper().strip()

    mapping = mav.mode_mapping() or {}
    if mode not in mapping:
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Unknown mode '{mode}'",
                "known_modes": sorted(list(mapping.keys())),
            },
        )

    mode_id = int(mapping[mode])

    with mav_io_lock:
        mav.mav.set_mode_send(
            target_system, mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, mode_id
        )

        t0 = time.time()
        while time.time() - t0 < confirm_timeout_sec:
            hb = mav.recv_match(type="HEARTBEAT", blocking=True, timeout=0.3)
            if hb:
                try:
                    cur_mode = mavutil.mode_string_v10(hb)
                    if cur_mode and cur_mode.upper() == mode:
                        return {
                            "ok": True,
                            "mode": mode,
                            "mode_id": mode_id,
                            "confirmed": True,
                        }
                except Exception:
                    pass

    return {"ok": True, "mode": mode, "mode_id": mode_id, "confirmed": False}


# =============================
# Mission upload helpers
# =============================
def _flush_mission_msgs(max_reads: int = 300):
    """
    Drain stale mission-protocol messages from RX buffer so a new upload starts clean.
    """
    if mav is None:
        return
    for _ in range(max_reads):
        msg = mav.recv_match(
            type=[
                "MISSION_REQUEST_INT",
                "MISSION_REQUEST",
                "MISSION_ACK",
                "MISSION_COUNT",
                "MISSION_ITEM_INT",
                "MISSION_ITEM",
                "MISSION_CURRENT",
            ],
            blocking=False,
        )
        if msg is None:
            break


def _mission_frame_from_string(frame: str) -> int:
    f = (frame or "").upper().strip()
    if f in ("GLOBAL_RELATIVE_ALT", "MAV_FRAME_GLOBAL_RELATIVE_ALT"):
        return int(mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT)
    if f in ("GLOBAL", "MAV_FRAME_GLOBAL"):
        return int(mavutil.mavlink.MAV_FRAME_GLOBAL)
    return int(mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT)


def _wait_for_mission_ack(timeout_s: float = 5.0) -> Optional[Any]:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        msg = mav.recv_match(type="MISSION_ACK", blocking=True, timeout=0.5)
        if msg:
            return msg
    return None


# NEW: prepend a START waypoint at current drone GPS and re-seq everything 0..N
def _prepend_start_and_reseq(req: MissionUploadReq) -> MissionUploadReq:
    """
    Add a START waypoint at currentPosition as seq 0, then make user WPs seq 1..N (preserving order).
    If we don't have a valid GPS position yet, return req unchanged.
    """
    with state_lock:
        pos = telemetry.get("currentPosition")

    if not pos or pos.get("latitude") is None or pos.get("longitude") is None:
        return req

    start_lat = float(pos["latitude"])
    start_lon = float(pos["longitude"])

    # Guard against bogus (0,0)
    if abs(start_lat) < 0.0001 and abs(start_lon) < 0.0001:
        return req

    start_alt = float(req.defaultAlt)

    start_wp = MissionWp(
        seq=0,
        lat=start_lat,
        lon=start_lon,
        alt=start_alt,
        hold=0,
        acceptanceRadius=0,
        speed=0,
    )

    resequenced = [start_wp]
    for i, w in enumerate(req.waypoints, start=1):
        resequenced.append(
            MissionWp(
                seq=i,
                lat=float(w.lat),
                lon=float(w.lon),
                alt=float(w.alt),
                hold=float(w.hold),
                acceptanceRadius=float(w.acceptanceRadius),
                speed=float(w.speed),
            )
        )

    return MissionUploadReq(
        frame=req.frame, defaultAlt=req.defaultAlt, waypoints=resequenced
    )


def _upload_mission_ardupilot(
    req: MissionUploadReq, timeout_s: float = 30.0
) -> Dict[str, Any]:
    """
    Robust ArduPilot mission upload handshake:
      - MISSION_CLEAR_ALL
      - MISSION_COUNT
      - respond to MISSION_REQUEST_INT / MISSION_REQUEST with MISSION_ITEM_INT
      - wait MISSION_ACK
    """
    ensure_connected()

    if not req.waypoints:
        raise HTTPException(status_code=400, detail="No waypoints provided")

    frame_id = _mission_frame_from_string(req.frame)

    # IMPORTANT: ignore client-provided seq and upload by list order (0..count-1)
    wps = list(req.waypoints)
    count = len(wps)
    items_by_seq = {i: wps[i] for i in range(count)}

    requested = set()
    sent = set()

    with mav_io_lock:
        _flush_mission_msgs()

        mav.mav.mission_clear_all_send(target_system, target_component)
        _wait_for_mission_ack(timeout_s=2.0)
        _flush_mission_msgs()

        mav.mav.mission_count_send(target_system, target_component, count)

        t_start = time.time()

        while len(sent) < count:
            if time.time() - t_start > timeout_s:
                missing = sorted(set(range(count)) - sent)
                raise HTTPException(
                    status_code=504,
                    detail={
                        "error": "Mission upload timed out",
                        "count": count,
                        "sent": sorted(list(sent)),
                        "missing": missing,
                        "requested": sorted(list(requested)),
                    },
                )

            msg = mav.recv_match(
                type=["MISSION_REQUEST_INT", "MISSION_REQUEST", "MISSION_ACK"],
                blocking=True,
                timeout=1.0,
            )

            if msg is None:
                continue

            mtype = msg.get_type()

            if mtype == "MISSION_ACK":
                if len(sent) < count:
                    raise HTTPException(
                        status_code=502,
                        detail={
                            "error": "Got MISSION_ACK before all items were sent",
                            "count": count,
                            "sent": sorted(list(sent)),
                            "ack_type": int(getattr(msg, "type", -1)),
                        },
                    )
                return {
                    "ok": True,
                    "count": count,
                    "sent": count,
                    "ack_type": int(getattr(msg, "type", -1)),
                }

            seq = int(getattr(msg, "seq", -1))
            requested.add(seq)

            if seq < 0 or seq >= count:
                raise HTTPException(
                    status_code=502,
                    detail={
                        "error": "FC requested out-of-range mission seq",
                        "seq": seq,
                        "count": count,
                    },
                )

            wp = items_by_seq.get(seq)
            if wp is None:
                raise HTTPException(
                    status_code=502,
                    detail={
                        "error": "No mission item provided for requested seq",
                        "seq": seq,
                    },
                )

            x = int(float(wp.lat) * 1e7)
            y = int(float(wp.lon) * 1e7)
            z = float(wp.alt)

            # Choose MAVLink command based on waypoint type
            wp_type = getattr(wp, "type", "waypoint") or "waypoint"
            if wp_type == "takeoff":
                command = int(mavutil.mavlink.MAV_CMD_NAV_TAKEOFF)
            elif wp_type == "land":
                command = int(mavutil.mavlink.MAV_CMD_NAV_LAND)
            else:
                command = int(mavutil.mavlink.MAV_CMD_NAV_WAYPOINT)

            mav.mav.mission_item_int_send(
                target_system,
                target_component,
                int(seq),
                int(frame_id),
                command,
                0,  # current
                1,  # autocontinue
                float(wp.hold),
                float(wp.acceptanceRadius),
                0.0,
                0.0,  # yaw
                x,
                y,
                z,
            )

            sent.add(seq)

        ack = _wait_for_mission_ack(timeout_s=5.0)
        if ack is None:
            raise HTTPException(
                status_code=504,
                detail={
                    "error": "Mission upload finished sending items but no MISSION_ACK received",
                    "count": count,
                    "sent": sorted(list(sent)),
                },
            )

        return {
            "ok": True,
            "count": count,
            "sent": count,
            "ack_type": int(getattr(ack, "type", -1)),
        }


# -----------------------------
# API endpoints
# -----------------------------
@app.get("/ports")
def get_ports():
    ports = []
    for p in list_ports.comports():
        ports.append(
            {
                "path": p.device,
                "manufacturer": p.manufacturer,
                "serialNumber": p.serial_number,
                "vendorId": p.vid,
                "productId": p.pid,
            }
        )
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
            detail="No MAVLink heartbeat received. Check Pixhawk power, radio wiring, and baud rate.",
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


@app.get("/tiles/{z}/{x}/{y}.png")
def tiles(z: int, x: int, y: int):
    if not os.path.exists(MBTILES_PATH):
        raise HTTPException(
            status_code=500, detail=f"MBTiles not found at {MBTILES_PATH}"
        )

    tile_y = (2**z - 1) - y if MBTILES_ASSUME_TMS else y

    con = sqlite3.connect(MBTILES_PATH)
    cur = con.cursor()
    cur.execute(
        "SELECT tile_data FROM tiles WHERE zoom_level=? AND tile_column=? AND tile_row=?",
        (z, x, tile_y),
    )
    row = cur.fetchone()
    con.close()

    if row is None:
        raise HTTPException(status_code=404, detail="Tile not found")

    data = row[0]

    if len(data) >= 2 and data[0] == 0xFF and data[1] == 0xD8:
        return Response(content=data, media_type="image/jpeg")
    return Response(content=data, media_type="image/png")


# auto mission endpoints
@app.post("/mission/upload")
def mission_upload(req: MissionUploadReq):
    # NEW: add START at current drone position and re-seq everything so seq=0 is expendable
    req2 = _prepend_start_and_reseq(req)
    out = _upload_mission_ardupilot(req2)
    return out


@app.get("/mission/download")
def mission_download():
    """
    Download the current mission from the Pixhawk using the MAVLink mission protocol.
    Returns a list of waypoints (NAV_WAYPOINT items only, skipping seq=0 home/start).
    """
    ensure_connected()

    with mav_io_lock:
        _flush_mission_msgs()

        # 1) Request the mission item count
        mav.mav.mission_request_list_send(target_system, target_component)

        # 2) Wait for MISSION_COUNT
        count_msg = None
        t0 = time.time()
        while time.time() - t0 < 5.0:
            msg = mav.recv_match(
                type=["MISSION_COUNT", "MISSION_ACK"], blocking=True, timeout=1.0
            )
            if msg is None:
                continue
            if msg.get_type() == "MISSION_ACK":
                return {
                    "ok": True,
                    "count": 0,
                    "waypoints": [],
                    "note": "Empty mission (ACK received)",
                }
            if msg.get_type() == "MISSION_COUNT":
                count_msg = msg
                break

        if count_msg is None:
            raise HTTPException(
                status_code=504,
                detail="Timed out waiting for MISSION_COUNT from Pixhawk",
            )

        total = int(count_msg.count)
        if total == 0:
            return {"ok": True, "count": 0, "waypoints": []}

        # 3) Request each mission item
        items = {}
        for seq in range(total):
            mav.mav.mission_request_int_send(target_system, target_component, seq)

            item_msg = None
            t1 = time.time()
            while time.time() - t1 < 3.0:
                msg = mav.recv_match(
                    type=["MISSION_ITEM_INT", "MISSION_ITEM", "MISSION_ACK"],
                    blocking=True,
                    timeout=1.0,
                )
                if msg is None:
                    continue
                if msg.get_type() == "MISSION_ACK":
                    break
                got_seq = int(getattr(msg, "seq", -1))
                if got_seq == seq:
                    item_msg = msg
                    break

            if item_msg is not None:
                items[seq] = item_msg

        # 4) Send MISSION_ACK to finalize
        mav.mav.mission_ack_send(
            target_system, target_component, mavutil.mavlink.MAV_MISSION_ACCEPTED
        )

    # 5) Convert to JSON-friendly waypoints (skip seq 0 which is the auto-prepended start WP)
    # Map MAVLink command IDs to our type strings
    _CMD_NAV_TAKEOFF = int(mavutil.mavlink.MAV_CMD_NAV_TAKEOFF)  # 22
    _CMD_NAV_LAND = int(mavutil.mavlink.MAV_CMD_NAV_LAND)  # 21

    waypoints = []
    for seq in sorted(items.keys()):
        if seq == 0:
            continue  # skip the auto-prepended start waypoint
        msg = items[seq]
        lat = float(getattr(msg, "x", 0)) / 1e7
        lon = float(getattr(msg, "y", 0)) / 1e7
        alt = float(getattr(msg, "z", 0))
        hold = float(getattr(msg, "param1", 0))
        acceptance_radius = float(getattr(msg, "param2", 0))
        command = int(getattr(msg, "command", 16))

        if command == _CMD_NAV_TAKEOFF:
            wp_type = "takeoff"
        elif command == _CMD_NAV_LAND:
            wp_type = "land"
        else:
            wp_type = "waypoint"

        waypoints.append(
            {
                "seq": seq,
                "lat": lat,
                "lon": lon,
                "alt": alt,
                "hold": hold,
                "acceptanceRadius": acceptance_radius,
                "speed": 0,
                "type": wp_type,
            }
        )

    return {
        "ok": True,
        "count": len(waypoints),
        "total_on_fc": total,
        "waypoints": waypoints,
    }


@app.post("/mission/clear")
def mission_clear():
    ensure_connected()
    with mav_io_lock:
        mav.mav.mission_clear_all_send(target_system, target_component)
        ack = _wait_for_mission_ack(timeout_s=3.0)
    return {"ok": True, "ack": bool(ack)}


@app.post("/mission/start")
def mission_start():
    ensure_connected()

    with mav_io_lock:
        mav.mav.command_long_send(
            target_system,
            target_component,
            mavutil.mavlink.MAV_CMD_DO_SET_MISSION_CURRENT,
            0,
            0,  # param1 = mission index
            0,
            0,
            0,
            0,
            0,
            0,
        )

    return set_copter_mode("AUTO")


@app.post("/mission/pause")
def mission_pause():
    return set_copter_mode("LOITER")


# ================================================================
# Crowd Density — MP4 Video Upload + CSRNet Inference
# ================================================================
import glob as _glob
import re as _re
import sys as _sys
import uuid as _uuid
import tempfile as _tempfile
import threading as _threading

# Background video processing state
_video_processing_lock = _threading.Lock()
_video_processing_status = {
    "processing": False,
    "processed_frames": 0,
    "total_frames": None,  # estimated total, known after first pass or None
    "error": None,
}

_DENSITY_SRC = os.path.abspath(os.path.join(BASE_DIR, "../../crowd_density/src"))
_CSRNET_CKPT = os.path.abspath(
    os.path.join(BASE_DIR, "../../crowd_density/checkpoints/best_csrnet_decent.pt")
)

# Directory to store processed video frames (cleared on each new upload AND on startup)
_VIDEO_FRAMES_DIR = os.path.join(BASE_DIR, "_video_density_frames")
os.makedirs(_VIDEO_FRAMES_DIR, exist_ok=True)
# Always start fresh — remove frames from previous server run
for _old in _glob.glob(os.path.join(_VIDEO_FRAMES_DIR, "*.png")) + _glob.glob(
    os.path.join(_VIDEO_FRAMES_DIR, "*.jpg")
):
    os.remove(_old)

# Override via env var when testing locally without a Pi
_LIVE_STREAM_URL = os.environ.get("DENSITY_STREAM_URL", "rtsp://10.42.0.1:8554/cam")

# Optional: pre-load heatmap videos from a folder on startup
_HEATMAP_VIDEOS_DIR = os.environ.get("HEATMAP_VIDEOS_DIR", "")

_csrnet_model = None


def _load_csrnet():
    """Lazy-load CSRNetLite once; returns None if weights or torch are unavailable."""
    global _csrnet_model
    if _csrnet_model is not None:
        return _csrnet_model
    if not os.path.exists(_CSRNET_CKPT):
        return None
    try:
        import torch

        if _DENSITY_SRC not in _sys.path:
            _sys.path.insert(0, _DENSITY_SRC)
        from model_csrnet import CSRNetLite  # type: ignore

        model = CSRNetLite()
        state = torch.load(_CSRNET_CKPT, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if isinstance(state, dict):
            state = {k.replace("module.", ""): v for k, v in state.items()}
        model.load_state_dict(state, strict=True)
        model.eval()
        # Use GPU if available (matches infer_video.py behaviour)
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(_device)
        print(f"[density] CSRNetLite loaded on {_device}")
        _csrnet_model = model
        return model
    except Exception as exc:
        import traceback

        traceback.print_exc()
        return None


# ImageNet stats — must match training preprocessing
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]

# Max long-edge resolution for inference.
# infer_video.py runs at full resolution; we cap at 1080 for a balance
# of speed and quality.  Bump to 9999 to match infer_video.py exactly.
_INFER_MAX_SIDE = 1080

# Max long-edge for the saved overlay images served to the frontend.
# Keeps file sizes reasonable without affecting inference quality.
_SERVE_MAX_SIDE = 960


def _process_frame_csrnet(frame_bgr):
    """Run CSRNetLite on a single BGR frame, return blended overlay BGR image.

    Mirrors the preprocessing and overlay logic from infer_video.py exactly.
    Runs inference at full resolution (no downscaling) so counts are accurate.
    """
    import cv2
    import numpy as np
    import torch

    model = _load_csrnet()
    if model is None:
        return frame_bgr, 0.0

    H, W = frame_bgr.shape[:2]

    # Pad to multiple of 4 (model output stride) — matches infer_video.py
    pad_h = (4 - H % 4) % 4
    pad_w = (4 - W % 4) % 4
    if pad_h > 0 or pad_w > 0:
        padded = cv2.copyMakeBorder(frame_bgr, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    else:
        padded = frame_bgr

    # Preprocess: BGR→RGB, /255, ImageNet normalize — matches infer_video.py
    img_rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array(_IMAGENET_MEAN, dtype=np.float32)
    std = np.array(_IMAGENET_STD, dtype=np.float32)
    img_rgb = (img_rgb - mean) / std
    tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0)

    # Run on the same device as the model (CPU or CUDA)
    _dev = next(model.parameters()).device
    tensor = tensor.to(_dev)

    with torch.no_grad():
        density = model(tensor).cpu().numpy()[0, 0]  # (pH/4, pW/4)

    # Undo the 100x scale applied during training
    density = density / 100.0

    # Crop padding from density map
    dh = H // 4
    dw = W // 4
    density = density[:dh, :dw]

    # Person count from raw density (before any visualization transforms)
    count = float(np.clip(density, 0, None).sum())

    # --- Heatmap overlay (matches infer_video.py make_heatmap_overlay) ---
    density_clipped = np.clip(density, 0, None)
    density_resized = cv2.resize(density_clipped, (W, H), interpolation=cv2.INTER_CUBIC)
    density_resized = np.clip(density_resized, 0, None)

    # Gaussian blur to spread crowd blobs
    density_resized = cv2.GaussianBlur(density_resized, (61, 61), 0)

    # Normalize so hottest spot hits 1.0
    d_max = density_resized.max()
    if d_max > 1e-6:
        norm_f = (density_resized / d_max).astype(np.float32)
    else:
        norm_f = np.zeros((H, W), dtype=np.float32)

    # Gamma < 1 spreads the red blobs wider
    norm_f = np.power(norm_f, 0.5)

    heatmap_gray = (norm_f * 255).astype(np.uint8)

    # Custom blue-to-red colormap (BGR order)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for i in range(256):
        ratio = i / 255.0
        lut[i, 0] = int(255 * (1 - ratio))  # Blue
        lut[i, 1] = 0  # Green
        lut[i, 2] = int(255 * ratio)  # Red
    heatmap_color = lut[heatmap_gray].astype(np.float32)

    # Per-pixel alpha blending: subtle blue background, strong red on crowds
    bg_alpha = 0.40
    crowd_alpha = 0.85
    per_pixel_alpha = bg_alpha + norm_f * (crowd_alpha - bg_alpha)
    per_pixel_alpha = np.stack([per_pixel_alpha] * 3, axis=-1)

    frame_f = frame_bgr.astype(np.float32)
    blended = frame_f * (1.0 - per_pixel_alpha) + heatmap_color * per_pixel_alpha

    result = np.clip(blended, 0, 255).astype(np.uint8)

    return result, count


from fastapi import File, UploadFile


def _draw_count(frame, count):
    """Draw the estimated person count on a frame (mutates in-place)."""
    import cv2

    text = f"Count: {count:.1f}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    fh, fw = frame.shape[:2]
    # Scale font relative to frame height so text is always readable
    scale = max(0.5, fh / 600.0)
    thickness = max(1, int(scale * 2))
    pad = max(6, int(8 * scale))  # padding inside the box
    gap = max(4, int(6 * scale))  # gap from frame edge to box
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    # Box top-left and bottom-right, inset from the top-left corner of frame
    box_x1, box_y1 = gap, gap
    box_x2 = gap + pad + tw + pad
    box_y2 = gap + pad + th + baseline + pad
    # Clamp to frame bounds
    box_x2 = min(box_x2, fw - 1)
    box_y2 = min(box_y2, fh - 1)
    cv2.rectangle(frame, (box_x1, box_y1), (box_x2, box_y2), (0, 0, 0), cv2.FILLED)
    # Text origin is bottom-left of the first character (above baseline)
    tx = gap + pad
    ty = gap + pad + th
    cv2.putText(
        frame, text, (tx, ty), font, scale, (255, 255, 255), thickness, cv2.LINE_AA
    )


_NUM_SAMPLE_FRAMES = 10  # number of evenly-spaced frames to extract


def _process_video_background(tmp_path: str, *, delete_after: bool = True, frame_offset: int = 0):
    """Extract N evenly-spaced frames from the video, run CSRNet on each."""
    import cv2

    try:
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            with _video_processing_lock:
                _video_processing_status["processing"] = False
                _video_processing_status["error"] = "Could not open video file"
            return 0

        total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_video_frames <= 0:
            with _video_processing_lock:
                _video_processing_status["processing"] = False
                _video_processing_status["error"] = "Could not determine frame count"
            return 0

        n_samples = min(_NUM_SAMPLE_FRAMES, total_video_frames)

        # Compute evenly-spaced frame indices
        sample_indices = [
            (
                int(round(i * (total_video_frames - 1) / (n_samples - 1)))
                if n_samples > 1
                else 0
            )
            for i in range(n_samples)
        ]

        saved_count = 0
        for target_idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            overlay, count = _process_frame_csrnet(frame)

            # Downscale the saved image for fast serving (does NOT affect inference)
            oh, ow = overlay.shape[:2]
            if max(oh, ow) > _SERVE_MAX_SIDE:
                s = _SERVE_MAX_SIDE / max(oh, ow)
                overlay = cv2.resize(
                    overlay,
                    (int(ow * s), int(oh * s)),
                    interpolation=cv2.INTER_AREA,
                )

            _draw_count(overlay, count)
            global_idx = frame_offset + saved_count
            print(
                f"  [density] frame {global_idx} (video idx {target_idx}) | count={count:.1f}"
            )
            out_path = os.path.join(_VIDEO_FRAMES_DIR, f"frame_{global_idx:05d}.jpg")
            cv2.imwrite(out_path, overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            saved_count += 1

            with _video_processing_lock:
                _video_processing_status["processed_frames"] = frame_offset + saved_count

        cap.release()

        with _video_processing_lock:
            _video_processing_status["total_frames"] = frame_offset + saved_count
            if saved_count == 0 and frame_offset == 0:
                _video_processing_status["error"] = "No frames could be extracted"
        return saved_count
    except Exception as exc:
        with _video_processing_lock:
            _video_processing_status["processing"] = False
            _video_processing_status["error"] = str(exc)
        return 0
    finally:
        if delete_after and os.path.exists(tmp_path):
            os.remove(tmp_path)


def _preload_heatmap_videos(folder: str):
    """Process all .mov/.mp4 videos from *folder* into density heatmap frames."""
    video_exts = (".mov", ".mp4", ".avi", ".mkv")
    videos = sorted(
        f for f in os.listdir(folder)
        if os.path.isfile(os.path.join(folder, f)) and f.lower().endswith(video_exts)
    )
    if not videos:
        print(f"  [density] No videos found in {folder}")
        with _video_processing_lock:
            _video_processing_status["processing"] = False
        return

    print(f"  [density] Pre-loading {len(videos)} video(s) from {folder}")
    with _video_processing_lock:
        _video_processing_status["processing"] = True
        _video_processing_status["processed_frames"] = 0
        _video_processing_status["total_frames"] = None
        _video_processing_status["error"] = None

    offset = 0
    for vname in videos:
        vpath = os.path.join(folder, vname)
        print(f"  [density] Processing {vname} (offset={offset})...")
        saved = _process_video_background(vpath, delete_after=False, frame_offset=offset)
        offset += saved

    with _video_processing_lock:
        _video_processing_status["processing"] = False
        _video_processing_status["total_frames"] = offset
    print(f"  [density] Pre-load complete — {offset} total frames")


# Kick off preloading in a background thread if HEATMAP_VIDEOS_DIR is set
if _HEATMAP_VIDEOS_DIR and os.path.isdir(_HEATMAP_VIDEOS_DIR):
    _threading.Thread(
        target=_preload_heatmap_videos, args=(_HEATMAP_VIDEOS_DIR,), daemon=True
    ).start()


def _process_uploaded_video(tmp_path: str):
    """Wrapper for single-video upload: sets processing=False when done."""
    _process_video_background(tmp_path, delete_after=True, frame_offset=0)
    with _video_processing_lock:
        _video_processing_status["processing"] = False


@app.post("/api/density/video/upload")
async def density_video_upload(file: UploadFile = File(...)):
    """
    Accept an MP4 video file, save it, and kick off background processing.
    Returns immediately so the frontend can poll for frames as they appear.
    """
    if not file.filename or not file.filename.lower().endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Only .mp4 files are supported")

    with _video_processing_lock:
        if _video_processing_status["processing"]:
            raise HTTPException(
                status_code=409, detail="A video is already being processed"
            )

    # Clear previous frames (both legacy .png and new .jpg)
    for old_file in _glob.glob(os.path.join(_VIDEO_FRAMES_DIR, "*.png")) + _glob.glob(
        os.path.join(_VIDEO_FRAMES_DIR, "*.jpg")
    ):
        os.remove(old_file)

    # Save uploaded file to a temp location using chunked streaming
    # to avoid reading the entire video into memory at once
    tmp_fd, tmp_path = _tempfile.mkstemp(suffix=".mp4")
    try:
        while True:
            chunk = await file.read(1024 * 1024)  # 1 MB chunks
            if not chunk:
                break
            os.write(tmp_fd, chunk)
        os.close(tmp_fd)
    except Exception:
        os.close(tmp_fd)
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise HTTPException(status_code=500, detail="Failed to save uploaded file")

    # Reset status and start background thread
    with _video_processing_lock:
        _video_processing_status["processing"] = True
        _video_processing_status["processed_frames"] = 0
        _video_processing_status["total_frames"] = None
        _video_processing_status["error"] = None

    thread = _threading.Thread(
        target=_process_uploaded_video, args=(tmp_path,), daemon=True
    )
    thread.start()

    return {"ok": True, "message": "Upload received, processing started"}


@app.get("/api/density/video/status")
def density_video_status():
    """Return the current background processing status."""
    with _video_processing_lock:
        return {
            "ok": True,
            "processing": _video_processing_status["processing"],
            "processed_frames": _video_processing_status["processed_frames"],
            "total_frames": _video_processing_status["total_frames"],
            "error": _video_processing_status["error"],
        }


@app.get("/api/density/video/frames")
def density_video_frames():
    """Return a list of processed frame filenames from the last uploaded video."""
    files = sorted(
        _glob.glob(os.path.join(_VIDEO_FRAMES_DIR, "frame_*.jpg"))
        + _glob.glob(os.path.join(_VIDEO_FRAMES_DIR, "frame_*.png"))
    )
    filenames = [os.path.basename(f) for f in files]
    return {"ok": True, "frames": filenames, "total": len(filenames)}


@app.get("/api/density/video/frame/{filename}")
def density_video_serve_frame(filename: str):
    """Serve a processed video frame image."""
    if not _re.match(r"^frame_\d{5}\.(png|jpg)$", filename):
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = os.path.join(_VIDEO_FRAMES_DIR, filename)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Frame not found")
    media = "image/jpeg" if filename.endswith(".jpg") else "image/png"
    return FileResponse(path, media_type=media)


# ================================================================
# Live Crowd Density — Pi stream + CSRNet inference
# ================================================================


@app.get("/api/density/live_frame")
def density_live_frame():
    """
    Grab one frame from the Pi RTSP stream (or webcam snapshot endpoint),
    run CSRNetLite inference, blend the JET heatmap over the original frame,
    and return a PNG.
    Falls back to the raw frame if the model is unavailable or inference fails.
    """
    import cv2
    import numpy as np

    # If the stream URL is an HTTP endpoint (e.g. stream_server /snapshot),
    # fetch a single JPEG via HTTP instead of opening a VideoCapture.
    if _LIVE_STREAM_URL.startswith("http://") or _LIVE_STREAM_URL.startswith("https://"):
        import requests as _req

        try:
            r = _req.get(_LIVE_STREAM_URL, timeout=5)
            r.raise_for_status()
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Cannot fetch snapshot from {_LIVE_STREAM_URL}: {exc}",
            )
        arr = np.frombuffer(r.content, dtype=np.uint8)
        frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            raise HTTPException(status_code=503, detail="Failed to decode snapshot JPEG")
    else:
        cap = cv2.VideoCapture(_LIVE_STREAM_URL)
        if not cap.isOpened():
            raise HTTPException(
                status_code=503,
                detail=f"Cannot open stream: {_LIVE_STREAM_URL}",
            )

        try:
            # Read several frames to flush buffered/stale data and get the freshest one
            frame_bgr = None
            for _ in range(5):
                ret, frame = cap.read()
                if ret and frame is not None:
                    frame_bgr = frame
        finally:
            cap.release()

        if frame_bgr is None:
            raise HTTPException(status_code=503, detail="Failed to read frame from stream")

    out_bgr, count = _process_frame_csrnet(frame_bgr)
    _draw_count(out_bgr, count)

    ok, buf = cv2.imencode(".png", out_bgr)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode frame as PNG")
    return Response(content=buf.tobytes(), media_type="image/png")
