from flask import Flask, Response, jsonify
from flask_cors import CORS
import cv2
import time

app = Flask(__name__)
CORS(app)  # allow React app from laptop to call this server

# ---------------------------------
# MANUAL COORDINATES – EDIT THESE
# ---------------------------------
# Put whatever coordinates you want here.
# When you change these and restart he script, the map will update.
CURRENT_LAT = 43.00896
CURRENT_LNG = -81.27432

# 43.00896, -81.27432
CURRENT_ALT = 15.2  # optional altitude
# 43.00431977921091, -81.27604622809058

# ------------- VIDEO (your existing stuff) ----------------
CAMERA_INDEX = 0
cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise RuntimeError(f"Could not open camera index {CAMERA_INDEX}")


def generate_frames():
    while True:
        success, frame = cap.read()
        if not success:
            continue
        ret, buffer = cv2.imencode(".jpg", frame)
        if not ret:
            continue
        frame_bytes = buffer.tobytes()
        yield (
            b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )


@app.route("/video")
def video():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


# ------------- TELEMETRY ----------------

# We keep a small history of pings so your trail/ ping list works
telemetry_state = {
    "currentPosition": {
        "latitude": CURRENT_LAT,
        "longitude": CURRENT_LNG,
    },
    "gpsPings": [],
}


@app.route("/telemetry")
def telemetry():
    """
    Return latest GPS data based on CURRENT_LAT / CURRENT_LNG.
    Edit those variables above and restart the script to change location.
    """
    now = time.time()

    # Update current position from the manual variables
    telemetry_state["currentPosition"]["latitude"] = float(CURRENT_LAT)
    telemetry_state["currentPosition"]["longitude"] = float(CURRENT_LNG)

    # Add a new ping to the history
    telemetry_state["gpsPings"].append(
        {
            "id": f"ping-{int(now)}",
            "latitude": float(CURRENT_LAT),
            "longitude": float(CURRENT_LNG),
            "timestamp": now,
            "altitude": float(CURRENT_ALT),
        }
    )

    # Keep only the last 50 pings
    telemetry_state["gpsPings"] = telemetry_state["gpsPings"][-50:]

    return jsonify(telemetry_state)


@app.route("/health")
def health():
    return "OK"


if __name__ == "__main__":
    try:
        app.run(host="0.0.0.0", port=8000, debug=False, threaded=True)
    finally:
        if cap.isOpened():
            cap.release()
