import React, { useCallback, useEffect, useRef, useState } from "react";

type StateCounts = {
  ACTIVE?: number;
  IDLE?: number;
  FALLEN?: number;
};

const STREAM_HOST = import.meta.env.VITE_STREAM_HOST ?? window.location.hostname;
const STREAM_PORT = import.meta.env.VITE_STREAM_PORT ?? "8890";
const STREAM_BASE = `http://${STREAM_HOST}:${STREAM_PORT}`;

// Raw + annotated are served by the same stream server.
const RAW_URL = `${STREAM_BASE}/cam/`;
const MJPEG_URL = `${STREAM_BASE}/cam_boxes/`;
const DETECTIONS_URL = `${STREAM_BASE}/detections/`;
const POLL_INTERVAL_MS = 2000;

const LABEL_COLOR: Record<string, string> = {
  ACTIVE: "#3fb950",
  IDLE: "#58a6ff",
  FALLEN: "#f85149",
};

type Props = {
  className?: string;
  mode?: "raw" | "boxes";
};

const CameraFeed: React.FC<Props> = React.memo(
  ({ className, mode = "raw" }) => (
    <div
      className={className}
      style={{
        position: "relative",
        width: "100%",
        height: "100%",
        overflow: "hidden",
        background: "#000",
      }}
    >
      {mode === "raw" ? <RawFeed /> : <BoxFeed />}
    </div>
  ),
);

const RawFeed: React.FC = () => (
  <img
    src={RAW_URL}
    alt="Raw camera feed"
    style={{
      position: "absolute",
      inset: 0,
      width: "100%",
      height: "100%",
      objectFit: "contain",
      display: "block",
    }}
  />
);

const BoxFeed: React.FC = () => {
  const [connected, setConnected] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [count, setCount] = useState(0);
  const [stateCounts, setStateCounts] = useState<StateCounts>({});
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const fetchDetections = useCallback(async () => {
    try {
      const res = await fetch(DETECTIONS_URL);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setConnected(true);
      setError(null);
      setCount(data.total ?? 0);
      setStateCounts(data.counts ?? {});
    } catch (e: unknown) {
      setConnected(false);
      setError(e instanceof Error ? e.message : "Cannot reach detection server");
    }
  }, []);

  useEffect(() => {
    fetchDetections();
    intervalRef.current = setInterval(fetchDetections, POLL_INTERVAL_MS);
    return () => {
      if (intervalRef.current) clearInterval(intervalRef.current);
    };
  }, [fetchDetections]);

  const hasFallen = (stateCounts.FALLEN ?? 0) > 0;

  return (
    <>
      {/* MJPEG annotated video — boxes/skeletons baked in, perfect sync */}
      <img
        src={MJPEG_URL}
        alt="Detection feed"
        style={{
          position: "absolute",
          inset: 0,
          width: "100%",
          height: "100%",
          objectFit: "contain",
          display: "block",
        }}
      />

      {!connected && (
        <div
          style={{
            position: "absolute",
            inset: 0,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            color: "#8b949e",
            fontSize: 13,
            background: "rgba(0,0,0,0.6)",
          }}
        >
          {error ?? "Connecting to detection server…"}
        </div>
      )}

      {/* Top-left: person count + state badges */}
      {connected && (
        <div
          style={{
            position: "absolute",
            top: 10,
            left: 10,
            display: "flex",
            flexDirection: "column",
            gap: 6,
          }}
        >
          <Badge
            label={`👤 ${count} person${count !== 1 ? "s" : ""}`}
            color="#fff"
            bg="rgba(0,0,0,0.55)"
          />
          {(stateCounts.ACTIVE ?? 0) > 0 && (
            <Badge
              label={`● ${stateCounts.ACTIVE} active`}
              color={LABEL_COLOR.ACTIVE}
            />
          )}
          {(stateCounts.IDLE ?? 0) > 0 && (
            <Badge
              label={`● ${stateCounts.IDLE} idle`}
              color={LABEL_COLOR.IDLE}
            />
          )}
          {(stateCounts.FALLEN ?? 0) > 0 && (
            <Badge
              label={`⚠ ${stateCounts.FALLEN} fallen`}
              color={LABEL_COLOR.FALLEN}
              pulse
            />
          )}
        </div>
      )}

      {/* Fallen alert banner */}
      {hasFallen && (
        <div
          style={{
            position: "absolute",
            bottom: 0,
            left: 0,
            right: 0,
            background: "rgba(248,81,73,0.85)",
            color: "#fff",
            textAlign: "center",
            padding: "8px 0",
            fontWeight: 700,
            fontSize: 14,
            letterSpacing: "0.05em",
          }}
        >
          ⚠ FALLEN PERSON DETECTED
        </div>
      )}
    </>
  );
};

const Badge: React.FC<{
  label: string;
  color: string;
  bg?: string;
  pulse?: boolean;
}> = ({ label, color, bg = "rgba(0,0,0,0.55)", pulse = false }) => (
  <div
    style={{
      background: bg,
      border: `1px solid ${color}`,
      borderRadius: 6,
      padding: "3px 10px",
      fontSize: 12,
      color,
      fontFamily: "monospace",
      backdropFilter: "none",
      animation: pulse ? "pulse 1s infinite" : undefined,
    }}
  >
    {label}
  </div>
);

export default CameraFeed;