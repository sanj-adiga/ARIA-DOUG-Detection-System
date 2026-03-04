import React, { useEffect, useRef, useState } from "react";

type StateCounts = {
  ACTIVE?: number;
  IDLE?: number;
  FALLEN?: number;
};

const RAW_URL = "http://10.42.0.1:8889/cam";
const MJPEG_URL = "http://10.42.0.134:8766/stream";
const WS_URL = "ws://10.42.0.134:8765";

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
  <iframe
    title="Camera"
    src={RAW_URL}
    allow="autoplay; fullscreen"
    sandbox="allow-same-origin allow-scripts allow-forms allow-popups"
    style={{
      position: "absolute",
      inset: 0,
      width: "100%",
      height: "100%",
      border: 0,
      display: "block",
    }}
  />
);

const BoxFeed: React.FC = () => {
  const wsRef = useRef<WebSocket | null>(null);
  const [connected, setConnected] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [count, setCount] = useState(0);
  const [stateCounts, setStateCounts] = useState<StateCounts>({});

  // ── WebSocket for lightweight JSON metadata (badges only) ────────────
  useEffect(() => {
    let dead = false;

    const connect = () => {
      if (dead) return;
      setError(null);
      const ws = new WebSocket(WS_URL);
      wsRef.current = ws;

      ws.onopen = () => setConnected(true);
      ws.onclose = () => {
        setConnected(false);
        if (!dead) setTimeout(connect, 2000);
      };
      ws.onerror = () => setError("Cannot reach detection server");

      ws.onmessage = (evt) => {
        if (typeof evt.data !== "string") return;
        try {
          const msg = JSON.parse(evt.data);
          if (msg.status === "connected") return;
          setCount(msg.count ?? 0);
          setStateCounts(msg.state_counts ?? {});
        } catch {
          /* ignore bad JSON */
        }
      };
    };

    connect();
    return () => {
      dead = true;
      wsRef.current?.close();
    };
  }, []);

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
      backdropFilter: "blur(4px)",
      animation: pulse ? "pulse 1s infinite" : undefined,
    }}
  >
    {label}
    {pulse && (
      <style>{`@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }`}</style>
    )}
  </div>
);

export default CameraFeed;
