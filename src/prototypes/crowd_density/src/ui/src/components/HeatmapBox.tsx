import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";

type HeatmapRecord = {
  id: string;
  ts_ms: number;
  filename: string;
  count_total: number;
  source: string;
  frame_index: number;
};

type JobStatus = {
  job_id: string | null;
  status: "idle" | "processing" | "done" | "error";
  total_frames: number;
  processed_frames: number;
  available_heatmaps: number;
  error: string | null;
};

const API_BASE = "http://127.0.0.1:8000";

export default function HeatmapBox() {
  const [frames, setFrames] = useState<HeatmapRecord[]>([]);
  const [jobStatus, setJobStatus] = useState<JobStatus | null>(null);
  const [currentIdx, setCurrentIdx] = useState(0);
  const [uploading, setUploading] = useState(false);
  const [playing, setPlaying] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const playRef = useRef(false);

  // Poll for status and new frames while processing or after done
  useEffect(() => {
    let active = true;

    async function poll() {
      while (active) {
        try {
          const res = await fetch(`${API_BASE}/api/status`);
          const status: { ok: boolean } & JobStatus = await res.json();
          if (!active) break;
          setJobStatus(status);

          // Fetch all available frames
          if (status.available_heatmaps > 0) {
            const framesRes = await fetch(
              `${API_BASE}/api/frames?offset=0&limit=${status.available_heatmaps}`
            );
            const framesData = await framesRes.json();
            if (framesData.ok && Array.isArray(framesData.records)) {
              setFrames(framesData.records);
            }
          }

          // Stop polling if idle or error (but keep polling during processing and briefly after done)
          if (status.status === "idle" || status.status === "error") {
            break;
          }
          if (status.status === "done") {
            // One final fetch then stop
            await new Promise((r) => setTimeout(r, 500));
            break;
          }
        } catch {
          // server might not be up yet
        }
        await new Promise((r) => setTimeout(r, 1000));
      }
    }

    poll();
    return () => {
      active = false;
    };
  }, [uploading]);

  // Auto-advance to latest frame while processing
  useEffect(() => {
    if (jobStatus?.status === "processing" && frames.length > 0) {
      setCurrentIdx(frames.length - 1);
    }
  }, [frames.length, jobStatus?.status]);

  // Slideshow playback
  useEffect(() => {
    playRef.current = playing;
  }, [playing]);

  useEffect(() => {
    if (!playing || frames.length === 0) return;
    let active = true;

    function step() {
      if (!active || !playRef.current) return;
      setCurrentIdx((prev) => {
        const next = prev + 1;
        if (next >= frames.length) {
          setPlaying(false);
          return prev;
        }
        return next;
      });
      setTimeout(step, 200);
    }

    step();
    return () => {
      active = false;
    };
  }, [playing, frames.length]);

  const currentFrame = frames[currentIdx] ?? null;

  const imageUrl = useMemo(() => {
    if (!currentFrame) return null;
    return `${API_BASE}/api/image/${currentFrame.id}`;
  }, [currentFrame?.id]);

  async function handleUpload() {
    const input = fileInputRef.current;
    if (!input?.files?.[0]) return;

    const file = input.files[0];
    if (!file.name.toLowerCase().endsWith(".mp4")) {
      alert("Please select an MP4 video file.");
      return;
    }

    setUploading(true);
    setFrames([]);
    setCurrentIdx(0);
    setPlaying(false);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const res = await fetch(`${API_BASE}/api/upload`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!data.ok) {
        alert(`Upload failed: ${data.detail || "unknown error"}`);
      }
    } catch (e) {
      alert(`Upload error: ${e}`);
    } finally {
      setUploading(false);
      if (input) input.value = "";
    }
  }

  const isProcessing = jobStatus?.status === "processing";
  const isDone = jobStatus?.status === "done";
  const hasFrames = frames.length > 0;

  const progressPct =
    jobStatus && jobStatus.total_frames > 0
      ? Math.round((jobStatus.processed_frames / jobStatus.total_frames) * 100)
      : 0;

  return (
    <div style={{ border: "1px solid #ddd", borderRadius: 12, padding: 16, maxWidth: 900 }}>
      <div style={{ marginBottom: 12 }}>
        <div style={{ fontSize: 18, fontWeight: 700, marginBottom: 4 }}>
          Crowd Density Estimation
        </div>
        <div style={{ fontSize: 12, color: "#666", marginBottom: 12 }}>
          Upload an MP4 video to generate crowd density heatmaps.
        </div>

        {/* Upload controls */}
        <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
          <input
            ref={fileInputRef}
            type="file"
            accept=".mp4,video/mp4"
            style={{ fontSize: 14 }}
          />
          <button
            onClick={handleUpload}
            disabled={uploading || isProcessing}
            style={{ padding: "6px 16px", fontSize: 14 }}
          >
            {isProcessing ? "Processing..." : "Upload & Process"}
          </button>
        </div>

        {/* Progress bar */}
        {(isProcessing || isDone) && (
          <div style={{ marginBottom: 8 }}>
            <div
              style={{
                background: "#eee",
                borderRadius: 4,
                height: 20,
                overflow: "hidden",
                position: "relative",
              }}
            >
              <div
                style={{
                  background: isDone ? "#4caf50" : "#2196f3",
                  height: "100%",
                  width: `${progressPct}%`,
                  transition: "width 0.3s",
                }}
              />
              <div
                style={{
                  position: "absolute",
                  top: 0,
                  left: 0,
                  right: 0,
                  textAlign: "center",
                  lineHeight: "20px",
                  fontSize: 12,
                  fontWeight: 600,
                  color: progressPct > 50 ? "#fff" : "#333",
                }}
              >
                {isProcessing
                  ? `Processing: ${progressPct}% (${jobStatus?.available_heatmaps ?? 0} frames ready)`
                  : `Done — ${frames.length} frames`}
              </div>
            </div>
          </div>
        )}

        {jobStatus?.status === "error" && (
          <div style={{ color: "red", marginBottom: 8 }}>
            Error: {jobStatus.error}
          </div>
        )}
      </div>

      {/* Heatmap display */}
      {hasFrames && (
        <div>
          <div
            style={{
              background: "#000",
              borderRadius: 8,
              overflow: "hidden",
              marginBottom: 8,
              display: "flex",
              justifyContent: "center",
              alignItems: "center",
              minHeight: 300,
            }}
          >
            {imageUrl && (
              <img
                src={imageUrl}
                alt={`Heatmap frame ${currentIdx + 1}`}
                style={{
                  maxWidth: "100%",
                  maxHeight: 540,
                  objectFit: "contain",
                  display: "block",
                }}
                draggable={false}
              />
            )}
          </div>

          {/* Playback controls */}
          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: 12,
              marginBottom: 8,
            }}
          >
            <button
              onClick={() => setCurrentIdx(0)}
              disabled={currentIdx === 0}
              style={{ padding: "4px 10px" }}
            >
              ⏮
            </button>
            <button
              onClick={() => setCurrentIdx(Math.max(0, currentIdx - 1))}
              disabled={currentIdx === 0}
              style={{ padding: "4px 10px" }}
            >
              ◀
            </button>
            <button
              onClick={() => {
                if (playing) {
                  setPlaying(false);
                } else {
                  if (currentIdx >= frames.length - 1) setCurrentIdx(0);
                  setPlaying(true);
                }
              }}
              disabled={frames.length < 2}
              style={{ padding: "4px 14px", fontWeight: 700 }}
            >
              {playing ? "⏸" : "▶"}
            </button>
            <button
              onClick={() =>
                setCurrentIdx(Math.min(frames.length - 1, currentIdx + 1))
              }
              disabled={currentIdx >= frames.length - 1}
              style={{ padding: "4px 10px" }}
            >
              ▶
            </button>
            <button
              onClick={() => setCurrentIdx(frames.length - 1)}
              disabled={currentIdx >= frames.length - 1}
              style={{ padding: "4px 10px" }}
            >
              ⏭
            </button>

            <input
              type="range"
              min={0}
              max={frames.length - 1}
              value={currentIdx}
              onChange={(e) => {
                setPlaying(false);
                setCurrentIdx(Number(e.target.value));
              }}
              style={{ flex: 1 }}
            />

            <span style={{ fontSize: 13, minWidth: 90, textAlign: "right" }}>
              {currentIdx + 1} / {frames.length}
            </span>
          </div>

          {/* Frame info */}
          {currentFrame && (
            <div style={{ fontSize: 13, color: "#555" }}>
              Estimated count: <strong>{currentFrame.count_total}</strong>
              {" — "}
              Frame {currentFrame.frame_index + 1}
            </div>
          )}
        </div>
      )}

      {!hasFrames && !isProcessing && (
        <div style={{ color: "#999", textAlign: "center", padding: 40 }}>
          No frames yet. Upload a video to get started.
        </div>
      )}
    </div>
  );
}
