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
# Crowd Density Slideshow Endpoints
# ================================================================
import glob as _glob
import shutil as _shutil
import re as _re

_DENSITY_FRAMES_DIR = os.path.abspath(
    os.path.join(BASE_DIR, "../../crowd_density/outputs/random_tests")
)
_DENSITY_SAVED_DIR = os.path.abspath(
    os.path.join(BASE_DIR, "../../crowd_density/data/saved")
)
os.makedirs(_DENSITY_SAVED_DIR, exist_ok=True)


@app.get("/api/density/frames")
def density_frames():
    """Return list of {prefix, frameFile, heatFile} pairs from the random_tests output folder."""
    frame_files = sorted(_glob.glob(os.path.join(_DENSITY_FRAMES_DIR, "*_frame.png")))
    pairs = []
    for f in frame_files:
        prefix = os.path.basename(f)[: -len("_frame.png")]
        heat_path = os.path.join(_DENSITY_FRAMES_DIR, f"{prefix}_heat.png")
        if os.path.exists(heat_path):
            pairs.append(
                {
                    "prefix": prefix,
                    "frameFile": f"{prefix}_frame.png",
                    "heatFile": f"{prefix}_heat.png",
                }
            )
    return {"ok": True, "frames": pairs, "total": len(pairs)}


@app.get("/api/density/img/{filename}")
def density_serve_img(filename: str):
    """Serve an image from the random_tests output directory."""
    if not _re.match(r"^[\w\-. ]+$", filename):
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = os.path.join(_DENSITY_FRAMES_DIR, filename)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(path, media_type="image/png")


@app.post("/api/density/save/{prefix}")
def density_save(prefix: str):
    """Save the overlay (heat + original blended) for a given prefix to the saved folder."""
    if not _re.match(r"^[\w\-. ]+$", prefix):
        raise HTTPException(status_code=400, detail="Invalid prefix")
    heat_path = os.path.join(_DENSITY_FRAMES_DIR, f"{prefix}_heat.png")
    frame_path = os.path.join(_DENSITY_FRAMES_DIR, f"{prefix}_frame.png")
    if not os.path.exists(heat_path):
        raise HTTPException(status_code=404, detail="Heat image not found")

    # Try to produce a blended overlay using cv2 for a better saved copy
    try:
        import cv2
        import numpy as np

        frame_bgr = cv2.imread(frame_path)
        heat_bgr = cv2.imread(heat_path)
        if frame_bgr is not None and heat_bgr is not None:
            H, W = frame_bgr.shape[:2]
            heat_rsz = cv2.resize(heat_bgr, (W, H), interpolation=cv2.INTER_CUBIC)
            blended = cv2.addWeighted(frame_bgr, 0.55, heat_rsz, 0.75, 0)
            dst = os.path.join(_DENSITY_SAVED_DIR, f"{prefix}_overlay.png")
            cv2.imwrite(dst, blended)
            return {"ok": True, "saved": os.path.basename(dst)}
    except Exception:
        pass

    # Fallback: just copy the heat image
    dst = os.path.join(_DENSITY_SAVED_DIR, f"{prefix}_heat.png")
    _shutil.copy2(heat_path, dst)
    return {"ok": True, "saved": os.path.basename(dst)}


# ================================================================
# Live Crowd Density — Pi stream + Baseline inference
# ================================================================
import sys as _sys

_BASELINE_CKPT = os.path.abspath(
    os.path.join(BASE_DIR, "../../crowd_density/checkpoints/best_baseline.pt")
)
_DENSITY_SRC = os.path.abspath(os.path.join(BASE_DIR, "../../crowd_density/src"))
# Override via env var when testing locally without a Pi
_LIVE_STREAM_URL = os.environ.get("DENSITY_STREAM_URL", "rtsp://10.42.0.1:8554/cam")

_baseline_model = None


def _load_baseline():
    """Lazy-load SmallDensityCNN (baseline) once; returns None if weights or torch are unavailable."""
    global _baseline_model
    if _baseline_model is not None:
        return _baseline_model
    if not os.path.exists(_BASELINE_CKPT):
        return None
    try:
        import torch

        if _DENSITY_SRC not in _sys.path:
            _sys.path.insert(0, _DENSITY_SRC)
        from model_baseline import SmallDensityCNN  # type: ignore

        model = SmallDensityCNN()
        model.load_state_dict(torch.load(_BASELINE_CKPT, map_location="cpu"))
        model.eval()
        _baseline_model = model
        return model
    except Exception:
        return None


@app.get("/api/density/live_frame")
def density_live_frame():
    """
    Grab one frame from the Pi RTSP stream, run SmallDensityCNN (baseline) inference,
    blend the JET heatmap over the original frame, and return a PNG.
    Falls back to the raw frame if the baseline model is unavailable or inference fails.
    """
    import cv2
    import numpy as np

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

    # Run baseline SmallDensityCNN if available
    out_bgr = frame_bgr
    try:
        import torch

        model = _load_baseline()
        if model is not None:
            img_rgb = (
                cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            )
            tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0)
            with torch.no_grad():
                pred = model(tensor).cpu().numpy()[0, 0]  # (H/4, W/4)

            heat_norm = (pred / (pred.max() + 1e-8) * 255).astype(np.uint8)
            heat_bgr = cv2.applyColorMap(heat_norm, cv2.COLORMAP_JET)

            H, W = frame_bgr.shape[:2]
            heat_bgr = cv2.resize(heat_bgr, (W, H), interpolation=cv2.INTER_CUBIC)
            out_bgr = cv2.addWeighted(frame_bgr, 0.55, heat_bgr, 0.75, 0)
    except Exception:
        pass  # return raw frame on any inference error

    ok, buf = cv2.imencode(".png", out_bgr)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode frame as PNG")
    return Response(content=buf.tobytes(), media_type="image/png")
