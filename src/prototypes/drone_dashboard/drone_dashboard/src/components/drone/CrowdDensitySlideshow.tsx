/**
 * CrowdDensitySlideshow
 *
 * Two modes selectable via tabs:
 *
 * "Frames" — cycles through pre-generated crowd-density output frames from
 *   crowd_density/outputs/random_tests/ served at /api/density/*.
 *   Auto-advances every 15 s, loops, with manual prev/next and save.
 *
 * "Live Stream" — connects to the Pi RTSP stream via the backend.
 *   Every 5 s the backend grabs one frame, runs CSRNetLite inference,
 *   blends the JET heatmap over the original, and returns a PNG.
 *   A "Connect to Pi Stream" button starts polling; "Disconnect" stops it.
 */

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Download,
  ChevronLeft,
  ChevronRight,
  Loader2,
  Radio,
  Signal,
  WifiOff,
} from "lucide-react";

const API_BASE = "http://localhost:8765";
const SLIDE_INTERVAL_MS = 15_000;
const LIVE_INTERVAL_MS = 5_000;

interface DensityFrame {
  prefix: string;
  frameFile: string;
  heatFile: string;
}

type Mode = "frames" | "live";

interface Props {
  className?: string;
}

// ── Root component with mode tabs ─────────────────────────────────────────────
const CrowdDensitySlideshow: React.FC<Props> = ({ className = "" }) => {
  const [mode, setMode] = useState<Mode>("frames");

  return (
    <div className={`h-full flex flex-col gap-1.5 ${className}`}>
      {/* Mode tabs */}
      <div className="flex gap-1 shrink-0">
        <button
          type="button"
          onClick={() => setMode("frames")}
          className={`flex-1 text-[10px] tracking-wider uppercase py-0.5 rounded hud-border transition-colors ${
            mode === "frames"
              ? "bg-primary/20 text-foreground"
              : "bg-card/30 text-muted-foreground hover:bg-card/50"
          }`}
        >
          Frames
        </button>
        <button
          type="button"
          onClick={() => setMode("live")}
          className={`flex-1 text-[10px] tracking-wider uppercase py-0.5 rounded hud-border transition-colors flex items-center justify-center gap-1 ${
            mode === "live"
              ? "bg-primary/20 text-foreground"
              : "bg-card/30 text-muted-foreground hover:bg-card/50"
          }`}
        >
          <Radio size={9} />
          Live Stream
        </button>
      </div>

      {mode === "frames" ? <SlideshowPane /> : <LivePane />}
    </div>
  );
};

// ── Slideshow pane ────────────────────────────────────────────────────────────
const SlideshowPane: React.FC = () => {
  const [frames, setFrames] = useState<DensityFrame[]>([]);
  const [idx, setIdx] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [saveMsg, setSaveMsg] = useState<string | null>(null);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  useEffect(() => {
    let alive = true;
    setLoading(true);
    setError(null);

    fetch(`${API_BASE}/api/density/frames`)
      .then((r) => r.json())
      .then((data) => {
        if (!alive) return;
        if (data.ok && Array.isArray(data.frames) && data.frames.length > 0) {
          setFrames(data.frames);
          setIdx(0);
        } else {
          setError("No density frames found. Run test_random_frames.py first.");
        }
      })
      .catch((e) => {
        if (!alive) return;
        setError(`Could not reach density API: ${e.message}`);
      })
      .finally(() => {
        if (alive) setLoading(false);
      });

    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    if (frames.length === 0) return;
    timerRef.current = setInterval(() => {
      setIdx((prev) => (prev + 1) % frames.length);
      setSaveMsg(null);
    }, SLIDE_INTERVAL_MS);
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, [frames.length]);

  const goTo = useCallback(
    (delta: number) => {
      if (frames.length === 0) return;
      setSaveMsg(null);
      setIdx((prev) => (prev + delta + frames.length) % frames.length);
      if (timerRef.current) clearInterval(timerRef.current);
      timerRef.current = setInterval(() => {
        setIdx((p) => (p + 1) % frames.length);
        setSaveMsg(null);
      }, SLIDE_INTERVAL_MS);
    },
    [frames.length]
  );

  const handleSave = useCallback(async () => {
    if (frames.length === 0) return;
    const frame = frames[idx];
    setSaving(true);
    setSaveMsg(null);
    try {
      const res = await fetch(
        `${API_BASE}/api/density/save/${encodeURIComponent(frame.prefix)}`,
        { method: "POST" }
      );
      const data = await res.json();
      setSaveMsg(data.ok ? `Saved: ${data.saved}` : "Save failed.");
    } catch (e: unknown) {
      setSaveMsg(`Error: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setSaving(false);
    }
  }, [frames, idx]);

  const current = frames[idx] ?? null;

  if (loading) {
    return (
      <div className="flex-1 rounded-lg bg-background/40 flex flex-col items-center justify-center gap-2 text-muted-foreground">
        <Loader2 className="animate-spin" size={22} />
        <span className="text-xs tracking-wider">Loading density frames…</span>
      </div>
    );
  }

  if (error || !current) {
    return (
      <div className="flex-1 rounded-lg bg-background/40 flex flex-col items-center justify-center gap-2 text-muted-foreground px-3 text-center">
        <span className="text-xs text-red-400/80">{error ?? "No frames available."}</span>
      </div>
    );
  }

  const frameUrl = `${API_BASE}/api/density/img/${encodeURIComponent(current.frameFile)}`;
  const heatUrl  = `${API_BASE}/api/density/img/${encodeURIComponent(current.heatFile)}`;

  return (
    <>
      {/* Image stack */}
      <div className="relative flex-1 rounded-lg overflow-hidden bg-black/60 min-h-0">
        <img
          key={`frame-${idx}`}
          src={frameUrl}
          alt="Original crowd frame"
          className="absolute inset-0 w-full h-full object-cover"
          style={{ opacity: 0.55 }}
          draggable={false}
        />
        <img
          key={`heat-${idx}`}
          src={heatUrl}
          alt="Density heatmap"
          className="absolute inset-0 w-full h-full object-cover"
          style={{ opacity: 0.82, mixBlendMode: "screen" }}
          draggable={false}
        />
        <div className="absolute top-1.5 left-2 text-[10px] font-mono bg-black/60 text-foreground/80 px-1.5 py-0.5 rounded">
          {idx + 1} / {frames.length}
        </div>
        <ProgressBar key={`pb-${idx}`} durationMs={SLIDE_INTERVAL_MS} />
      </div>

      {/* Controls */}
      <div className="flex items-center gap-1.5 shrink-0">
        <button
          type="button"
          onClick={() => goTo(-1)}
          className="hud-border bg-card/50 rounded p-1 hover:bg-card/70 transition-colors text-muted-foreground hover:text-foreground"
          title="Previous frame"
        >
          <ChevronLeft size={14} />
        </button>
        <span className="flex-1 text-[10px] font-mono text-muted-foreground truncate leading-none">
          {current.prefix}
        </span>
        <button
          type="button"
          onClick={handleSave}
          disabled={saving}
          className="hud-border bg-card/50 rounded px-2 py-1 text-[10px] tracking-wider uppercase flex items-center gap-1 hover:bg-card/70 transition-colors disabled:opacity-50"
          title="Save overlay image"
        >
          {saving ? <Loader2 size={11} className="animate-spin" /> : <Download size={11} />}
          Save
        </button>
        <button
          type="button"
          onClick={() => goTo(1)}
          className="hud-border bg-card/50 rounded p-1 hover:bg-card/70 transition-colors text-muted-foreground hover:text-foreground"
          title="Next frame"
        >
          <ChevronRight size={14} />
        </button>
      </div>

      {saveMsg && (
        <div className="text-[10px] text-green-400/80 truncate shrink-0">{saveMsg}</div>
      )}
    </>
  );
};

// ── Live stream pane ──────────────────────────────────────────────────────────
const LivePane: React.FC = () => {
  const [connected, setConnected] = useState(false);
  const [imgSrc, setImgSrc] = useState<string | null>(null);
  const [fetching, setFetching] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastUpdated, setLastUpdated] = useState<Date | null>(null);
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const prevBlobRef = useRef<string | null>(null);

  const fetchFrame = useCallback(async () => {
    setFetching(true);
    setError(null);
    try {
      const res = await fetch(`${API_BASE}/api/density/live_frame`);
      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        throw new Error((data as { detail?: string }).detail ?? `HTTP ${res.status}`);
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      if (prevBlobRef.current) URL.revokeObjectURL(prevBlobRef.current);
      prevBlobRef.current = url;
      setImgSrc(url);
      setLastUpdated(new Date());
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setFetching(false);
    }
  }, []);

  const connect = useCallback(() => {
    setConnected(true);
    setError(null);
    fetchFrame();
    intervalRef.current = setInterval(fetchFrame, LIVE_INTERVAL_MS);
  }, [fetchFrame]);

  const disconnect = useCallback(() => {
    setConnected(false);
    if (intervalRef.current) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    if (prevBlobRef.current) {
      URL.revokeObjectURL(prevBlobRef.current);
      prevBlobRef.current = null;
    }
    setImgSrc(null);
    setLastUpdated(null);
    setError(null);
  }, []);

  // Cleanup on unmount or mode switch
  useEffect(() => {
    return () => {
      if (intervalRef.current) clearInterval(intervalRef.current);
      if (prevBlobRef.current) URL.revokeObjectURL(prevBlobRef.current);
    };
  }, []);

  if (!connected) {
    return (
      <div className="flex-1 rounded-lg bg-background/40 flex flex-col items-center justify-center gap-3 text-muted-foreground">
        <Signal size={28} className="opacity-40" />
        <span className="text-[11px] tracking-wider text-center px-4">
          Connect to Pi stream for live crowd density analysis
        </span>
        <button
          type="button"
          onClick={connect}
          className="hud-border bg-primary/20 hover:bg-primary/30 text-foreground rounded px-3 py-1.5 text-[11px] tracking-wider uppercase flex items-center gap-1.5 transition-colors"
        >
          <Radio size={12} />
          Connect to Pi Stream
        </button>
      </div>
    );
  }

  return (
    <>
      {/* Image area */}
      <div className="relative flex-1 rounded-lg overflow-hidden bg-black/60 min-h-0">
        {imgSrc ? (
          <img
            src={imgSrc}
            alt="Live crowd density overlay"
            className="absolute inset-0 w-full h-full object-cover"
            draggable={false}
          />
        ) : (
          <div className="absolute inset-0 flex items-center justify-center gap-2 text-muted-foreground">
            <Loader2 className="animate-spin" size={20} />
            <span className="text-xs">Fetching frame…</span>
          </div>
        )}

        {/* Fetching pulse dot */}
        {fetching && (
          <div className="absolute top-1.5 right-1.5 w-2 h-2 rounded-full bg-green-400 animate-pulse" />
        )}

        {/* LIVE badge */}
        <div className="absolute top-1.5 left-2 text-[10px] font-mono bg-black/60 text-green-400 px-1.5 py-0.5 rounded flex items-center gap-1">
          <span className="w-1.5 h-1.5 rounded-full bg-green-400 inline-block animate-pulse" />
          LIVE
        </div>

        {/* 5 s refresh progress bar — resets on each new frame */}
        {imgSrc && (
          <ProgressBar
            key={lastUpdated?.getTime() ?? 0}
            durationMs={LIVE_INTERVAL_MS}
          />
        )}

        {/* Error overlay */}
        {error && (
          <div className="absolute bottom-4 left-2 right-2 bg-red-900/70 text-red-200 text-[10px] px-2 py-1 rounded truncate">
            {error}
          </div>
        )}
      </div>

      {/* Controls row */}
      <div className="flex items-center gap-1.5 shrink-0">
        <span className="flex-1 text-[10px] font-mono text-muted-foreground truncate leading-none">
          {lastUpdated
            ? `Updated ${lastUpdated.toLocaleTimeString()}`
            : "Waiting for frame…"}
        </span>
        <button
          type="button"
          onClick={disconnect}
          className="hud-border bg-red-900/40 hover:bg-red-900/60 text-red-300 rounded px-2 py-1 text-[10px] tracking-wider uppercase flex items-center gap-1 transition-colors"
        >
          <WifiOff size={11} />
          Disconnect
        </button>
      </div>
    </>
  );
};

// ── Progress bar ──────────────────────────────────────────────────────────────
const ProgressBar: React.FC<{ durationMs: number }> = ({ durationMs }) => {
  const [pct, setPct] = useState(0);
  const startRef = useRef(Date.now());

  useEffect(() => {
    startRef.current = Date.now();
    setPct(0);
    const id = setInterval(() => {
      const elapsed = Date.now() - startRef.current;
      setPct(Math.min(100, (elapsed / durationMs) * 100));
    }, 100);
    return () => clearInterval(id);
  }, [durationMs]);

  return (
    <div className="absolute bottom-0 left-0 right-0 h-[3px] bg-white/10">
      <div
        className="h-full bg-primary/70 transition-none"
        style={{ width: `${pct}%` }}
      />
    </div>
  );
};

export default CrowdDensitySlideshow;
