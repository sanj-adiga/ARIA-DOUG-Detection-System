import React, { useCallback, useEffect, useRef, useState } from "react";

type StateCounts = {
  ACTIVE?: number;
  IDLE?: number;
  FALLEN?: number;
};

type Thresholds = {
  idle_vel_thresh: number;
  idle_confirm_frames: number;
  active_confirm_frames: number;
  fall_aspect_thresh: number;
  fall_hip_drop_thresh: number;
  fall_confirm_frames: number;
  recover_frames: number;
};

const DEFAULT_THRESHOLDS: Thresholds = {
  idle_vel_thresh: 8.0,
  idle_confirm_frames: 20,
  active_confirm_frames: 8,
  fall_aspect_thresh: 1.15,
  fall_hip_drop_thresh: 0.30,
  fall_confirm_frames: 4,
  recover_frames: 30,
};

const THRESHOLD_META: {
  key: keyof Thresholds;
  label: string;
  min: number;
  max: number;
  step: number;
  unit: string;
  description: string;
  group: "idle" | "fall" | "recovery";
}[] = [
  {
    key: "idle_vel_thresh",
    label: "Idle Velocity",
    min: 0,
    max: 40,
    step: 0.5,
    unit: "px/f",
    description: "Keypoint speed below which a person is considered idle",
    group: "idle",
  },
  {
    key: "idle_confirm_frames",
    label: "Idle Confirm",
    min: 1,
    max: 60,
    step: 1,
    unit: "frames",
    description: "Frames below idle threshold before IDLE state is confirmed",
    group: "idle",
  },
  {
    key: "active_confirm_frames",
    label: "Active Confirm",
    min: 1,
    max: 30,
    step: 1,
    unit: "frames",
    description: "Frames above idle threshold before ACTIVE state is confirmed",
    group: "idle",
  },
  {
    key: "fall_aspect_thresh",
    label: "Fall Aspect Ratio",
    min: 0.5,
    max: 3.0,
    step: 0.05,
    unit: "w/h",
    description: "Bounding box width/height ratio that triggers a fall signal",
    group: "fall",
  },
  {
    key: "fall_hip_drop_thresh",
    label: "Hip Drop",
    min: 0,
    max: 1.0,
    step: 0.01,
    unit: "norm",
    description: "Normalised hip Y drop per frame to trigger a fall signal",
    group: "fall",
  },
  {
    key: "fall_confirm_frames",
    label: "Fall Confirm",
    min: 1,
    max: 20,
    step: 1,
    unit: "frames",
    description: "Consecutive fall-signal frames before FALLEN is confirmed",
    group: "fall",
  },
  {
    key: "recover_frames",
    label: "Recovery Frames",
    min: 1,
    max: 90,
    step: 1,
    unit: "frames",
    description: "Active frames needed to exit FALLEN back to ACTIVE",
    group: "recovery",
  },
];

const RAW_URL = "http://10.42.0.1:8889/cam";
const STREAM_SERVER = `http://${window.location.hostname}:8890`;
const MJPEG_URL = `${STREAM_SERVER}/cam_boxes`;
const DETECTIONS_URL = `${STREAM_SERVER}/detections`;
const THRESHOLDS_URL = `${STREAM_SERVER}/thresholds`;
const POLL_INTERVAL_MS = 1000;

const LABEL_COLOR: Record<string, string> = {
  ACTIVE: "#3fb950",
  IDLE: "#58a6ff",
  FALLEN: "#f85149",
};

const GROUP_COLOR: Record<string, string> = {
  idle: "#58a6ff",
  fall: "#f85149",
  recovery: "#3fb950",
};

const GROUP_LABEL: Record<string, string> = {
  idle: "IDLE DETECTION",
  fall: "FALL DETECTION",
  recovery: "RECOVERY",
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
  const [connected, setConnected] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [count, setCount] = useState(0);
  const [stateCounts, setStateCounts] = useState<StateCounts>({});
  const [showPanel, setShowPanel] = useState(false);
  const [thresholds, setThresholds] = useState<Thresholds>(DEFAULT_THRESHOLDS);
  const [localThresholds, setLocalThresholds] = useState<Thresholds>(DEFAULT_THRESHOLDS);
  const [saving, setSaving] = useState(false);
  const [saveStatus, setSaveStatus] = useState<"idle" | "ok" | "err">("idle");
  const [resetting, setResetting] = useState(false);
  const [tooltip, setTooltip] = useState<string | null>(null);
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // Fetch detections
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

  // Fetch thresholds from server on mount
  const fetchThresholds = useCallback(async () => {
    try {
      const res = await fetch(THRESHOLDS_URL);
      if (!res.ok) return;
      const data: Thresholds = await res.json();
      setThresholds(data);
      setLocalThresholds(data);
    } catch {
      // silently ignore — use defaults
    }
  }, []);

  useEffect(() => {
    fetchDetections();
    fetchThresholds();
    intervalRef.current = setInterval(fetchDetections, POLL_INTERVAL_MS);
    return () => {
      if (intervalRef.current) clearInterval(intervalRef.current);
      if (debounceRef.current) clearTimeout(debounceRef.current);
    };
  }, [fetchDetections, fetchThresholds]);

  const hasFallen = (stateCounts.FALLEN ?? 0) > 0;

  // Slider change — update local immediately, debounce server write
  const handleSliderChange = useCallback(
    (key: keyof Thresholds, value: number) => {
      setLocalThresholds((prev) => ({ ...prev, [key]: value }));
      if (debounceRef.current) clearTimeout(debounceRef.current);
      debounceRef.current = setTimeout(async () => {
        try {
          setSaving(true);
          const res = await fetch(THRESHOLDS_URL, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ [key]: value }),
          });
          if (!res.ok) throw new Error();
          const updated: Thresholds = await res.json();
          setThresholds(updated);
          setLocalThresholds(updated);
          setSaveStatus("ok");
        } catch {
          setSaveStatus("err");
        } finally {
          setSaving(false);
          setTimeout(() => setSaveStatus("idle"), 1500);
        }
      }, 350);
    },
    [],
  );

  const handleReset = useCallback(async () => {
    setResetting(true);
    try {
      const res = await fetch(`${THRESHOLDS_URL}/reset`, { method: "POST" });
      if (!res.ok) throw new Error();
      const data: Thresholds = await res.json();
      setThresholds(data);
      setLocalThresholds(data);
      setSaveStatus("ok");
    } catch {
      setSaveStatus("err");
    } finally {
      setResetting(false);
      setTimeout(() => setSaveStatus("idle"), 1500);
    }
  }, []);

  const isDirty = JSON.stringify(localThresholds) !== JSON.stringify(thresholds);

  const groups = ["idle", "fall", "recovery"] as const;

  return (
    <>
      {/* MJPEG annotated video */}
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
            pointerEvents: "none",
          }}
        >
          {error ?? "Connecting to detection server…"}
        </div>
      )}

      {/* Top-left badges */}
      {connected && (
        <div
          style={{
            position: "absolute",
            top: 10,
            left: 10,
            display: "flex",
            flexDirection: "column",
            gap: 6,
            pointerEvents: "none",
          }}
        >
          <Badge
            label={`👤 ${count} person${count !== 1 ? "s" : ""}`}
            color="#fff"
            bg="rgba(0,0,0,0.55)"
          />
          {(stateCounts.ACTIVE ?? 0) > 0 && (
            <Badge label={`● ${stateCounts.ACTIVE} active`} color={LABEL_COLOR.ACTIVE} />
          )}
          {(stateCounts.IDLE ?? 0) > 0 && (
            <Badge label={`● ${stateCounts.IDLE} idle`} color={LABEL_COLOR.IDLE} />
          )}
          {(stateCounts.FALLEN ?? 0) > 0 && (
            <Badge label={`⚠ ${stateCounts.FALLEN} fallen`} color={LABEL_COLOR.FALLEN} pulse />
          )}
        </div>
      )}

      {/* ── Tune button (bottom-right) ── */}
      <button
        onClick={() => setShowPanel((p) => !p)}
        style={{
          position: "absolute",
          bottom: hasFallen ? 44 : 10,
          right: 10,
          display: "flex",
          alignItems: "center",
          gap: 6,
          background: showPanel ? "rgba(255,255,255,0.12)" : "rgba(0,0,0,0.55)",
          border: `1px solid ${showPanel ? "rgba(255,255,255,0.35)" : "rgba(255,255,255,0.15)"}`,
          borderRadius: 8,
          padding: "5px 12px",
          color: "#e6edf3",
          fontSize: 12,
          fontFamily: "'DM Mono', 'Fira Code', monospace",
          cursor: "pointer",
          backdropFilter: "blur(6px)",
          letterSpacing: "0.06em",
          transition: "background 0.15s, border-color 0.15s, bottom 0.15s",
          zIndex: 10,
        }}
      >
        <TuneIcon />
        TUNE
      </button>

      {/* ── Threshold panel (opens upward from bottom-right) ── */}
      {showPanel && (
        <div
          style={{
            position: "absolute",
            bottom: hasFallen ? 84 : 50,
            right: 10,
            width: 310,
            maxHeight: "calc(100% - 100px)",
            overflowY: "auto",
            background: "rgba(13,17,23,0.92)",
            border: "1px solid rgba(255,255,255,0.1)",
            borderRadius: 12,
            padding: "14px 16px 16px",
            backdropFilter: "blur(16px)",
            zIndex: 20,
            boxShadow: "0 8px 40px rgba(0,0,0,0.6)",
          }}
        >
          {/* Panel header */}
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 14 }}>
            <span style={{
              fontFamily: "'DM Mono', 'Fira Code', monospace",
              fontSize: 11,
              letterSpacing: "0.1em",
              color: "#8b949e",
              textTransform: "uppercase",
            }}>
              State Thresholds
            </span>
            <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
              {saveStatus === "ok" && <span style={{ fontSize: 11, color: "#3fb950" }}>✓ saved</span>}
              {saveStatus === "err" && <span style={{ fontSize: 11, color: "#f85149" }}>✗ error</span>}
              {saving && <span style={{ fontSize: 11, color: "#8b949e" }}>saving…</span>}
              <button
                onClick={handleReset}
                disabled={resetting}
                style={{
                  background: "rgba(255,255,255,0.07)",
                  border: "1px solid rgba(255,255,255,0.12)",
                  borderRadius: 5,
                  padding: "3px 8px",
                  color: "#8b949e",
                  fontSize: 10,
                  fontFamily: "monospace",
                  cursor: "pointer",
                  letterSpacing: "0.05em",
                }}
              >
                {resetting ? "…" : "RESET"}
              </button>
            </div>
          </div>

          {/* Grouped sliders */}
          {groups.map((group) => (
            <div key={group} style={{ marginBottom: 16 }}>
              <div style={{
                display: "flex",
                alignItems: "center",
                gap: 6,
                marginBottom: 8,
              }}>
                <div style={{
                  width: 3,
                  height: 12,
                  borderRadius: 2,
                  background: GROUP_COLOR[group],
                }} />
                <span style={{
                  fontFamily: "'DM Mono', 'Fira Code', monospace",
                  fontSize: 9,
                  letterSpacing: "0.12em",
                  color: GROUP_COLOR[group],
                  opacity: 0.85,
                }}>
                  {GROUP_LABEL[group]}
                </span>
              </div>

              {THRESHOLD_META.filter((m) => m.group === group).map((meta) => (
                <ThresholdSlider
                  key={meta.key}
                  meta={meta}
                  value={localThresholds[meta.key]}
                  groupColor={GROUP_COLOR[group]}
                  onChange={(v) => handleSliderChange(meta.key, v)}
                  onTooltip={setTooltip}
                  activeTooltip={tooltip}
                />
              ))}
            </div>
          ))}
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

// ── Individual slider row ────────────────────────────────────────────────────

const ThresholdSlider: React.FC<{
  meta: typeof THRESHOLD_META[number];
  value: number;
  groupColor: string;
  onChange: (v: number) => void;
  onTooltip: (t: string | null) => void;
  activeTooltip: string | null;
}> = ({ meta, value, groupColor, onChange, onTooltip, activeTooltip }) => {
  const pct = ((value - meta.min) / (meta.max - meta.min)) * 100;
  const showTip = activeTooltip === meta.key;

  return (
    <div style={{ marginBottom: 10 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 5 }}>
          <span style={{
            fontFamily: "'DM Mono', 'Fira Code', monospace",
            fontSize: 11,
            color: "#c9d1d9",
          }}>
            {meta.label}
          </span>
          {/* Info icon */}
          <span
            onMouseEnter={() => onTooltip(meta.key)}
            onMouseLeave={() => onTooltip(null)}
            style={{
              width: 14,
              height: 14,
              borderRadius: "50%",
              border: "1px solid rgba(255,255,255,0.2)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              fontSize: 9,
              color: "#8b949e",
              cursor: "help",
              position: "relative",
              flexShrink: 0,
            }}
          >
            ?
            {showTip && (
              <div style={{
                position: "absolute",
                bottom: "calc(100% + 6px)",
                left: "50%",
                transform: "translateX(-50%)",
                background: "rgba(22,27,34,0.97)",
                border: "1px solid rgba(255,255,255,0.12)",
                borderRadius: 6,
                padding: "6px 9px",
                width: 200,
                fontSize: 10,
                color: "#8b949e",
                fontFamily: "sans-serif",
                lineHeight: 1.4,
                zIndex: 30,
                pointerEvents: "none",
                whiteSpace: "normal",
                boxShadow: "0 4px 16px rgba(0,0,0,0.5)",
              }}>
                {meta.description}
              </div>
            )}
          </span>
        </div>
        <span style={{
          fontFamily: "'DM Mono', 'Fira Code', monospace",
          fontSize: 11,
          color: groupColor,
          minWidth: 52,
          textAlign: "right",
        }}>
          {meta.step < 1 ? value.toFixed(meta.step < 0.05 ? 2 : 1) : value} {meta.unit}
        </span>
      </div>

      {/* Custom slider track */}
      <div style={{ position: "relative", height: 20, display: "flex", alignItems: "center" }}>
        {/* Track background */}
        <div style={{
          position: "absolute",
          left: 0,
          right: 0,
          height: 3,
          background: "rgba(255,255,255,0.08)",
          borderRadius: 2,
        }} />
        {/* Track fill */}
        <div style={{
          position: "absolute",
          left: 0,
          width: `${pct}%`,
          height: 3,
          background: groupColor,
          borderRadius: 2,
          opacity: 0.8,
        }} />
        {/* Native range input (transparent, on top) */}
        <input
          type="range"
          min={meta.min}
          max={meta.max}
          step={meta.step}
          value={value}
          onChange={(e) => onChange(Number(e.target.value))}
          style={{
            position: "absolute",
            left: 0,
            right: 0,
            width: "100%",
            opacity: 0,
            height: 20,
            cursor: "pointer",
            margin: 0,
            padding: 0,
          }}
        />
        {/* Custom thumb */}
        <div style={{
          position: "absolute",
          left: `calc(${pct}% - 7px)`,
          width: 14,
          height: 14,
          borderRadius: "50%",
          background: "#0d1117",
          border: `2px solid ${groupColor}`,
          boxShadow: `0 0 6px ${groupColor}55`,
          pointerEvents: "none",
          transition: "box-shadow 0.1s",
        }} />
      </div>

      {/* Min/max labels */}
      <div style={{ display: "flex", justifyContent: "space-between" }}>
        <span style={{ fontSize: 9, color: "rgba(255,255,255,0.2)", fontFamily: "monospace" }}>{meta.min}</span>
        <span style={{ fontSize: 9, color: "rgba(255,255,255,0.2)", fontFamily: "monospace" }}>{meta.max}</span>
      </div>
    </div>
  );
};

// ── Shared UI atoms ──────────────────────────────────────────────────────────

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

const TuneIcon: React.FC = () => (
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <line x1="4" y1="21" x2="4" y2="14" />
    <line x1="4" y1="10" x2="4" y2="3" />
    <line x1="12" y1="21" x2="12" y2="12" />
    <line x1="12" y1="8" x2="12" y2="3" />
    <line x1="20" y1="21" x2="20" y2="16" />
    <line x1="20" y1="12" x2="20" y2="3" />
    <line x1="1" y1="14" x2="7" y2="14" />
    <line x1="9" y1="8" x2="15" y2="8" />
    <line x1="17" y1="16" x2="23" y2="16" />
  </svg>
);

export default CameraFeed;
