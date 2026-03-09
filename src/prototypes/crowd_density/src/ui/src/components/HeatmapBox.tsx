import React, { useEffect, useMemo, useRef, useState } from "react";

type HeatmapRecord = {
  id: string;
  ts_ms: number;
  filename: string;
  count_total: number;
  count_roi: number;
  roi: [number, number, number, number];
  source: "webcam" | "demo";
};

const API_BASE = "http://127.0.0.1:8000";

function clamp01(v: number) {
  return Math.max(0, Math.min(1, v));
}

function normalizeRoi(a: [number, number, number, number]): [number, number, number, number] {
  let [x1, y1, x2, y2] = a;
  x1 = clamp01(x1);
  y1 = clamp01(y1);
  x2 = clamp01(x2);
  y2 = clamp01(y2);

  if (x1 > x2) [x1, x2] = [x2, x1];
  if (y1 > y2) [y1, y2] = [y2, y1];

  if (Math.abs(x2 - x1) < 1e-6) x2 = clamp01(x1 + 0.001);
  if (Math.abs(y2 - y1) < 1e-6) y2 = clamp01(y1 + 0.001);

  return [x1, y1, x2, y2];
}

export default function HeatmapBox() {
  const imgRef = useRef<HTMLImageElement | null>(null);

  const [latest, setLatest] = useState<HeatmapRecord | null>(null);
  const [history, setHistory] = useState<HeatmapRecord[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const [roi, setRoi] = useState<[number, number, number, number]>([0.1, 0.1, 0.9, 0.9]);
  const [dragging, setDragging] = useState(false);
  const dragStart = useRef<{ x: number; y: number } | null>(null);

  const selected = useMemo(() => {
    const id = selectedId ?? latest?.id ?? null;
    if (!id) return null;
    return history.find(h => h.id === id) ?? (latest?.id === id ? latest : null);
  }, [selectedId, latest, history]);

  const selectedImageUrl = useMemo(() => {
    if (!selected?.id) return null;
    return `${API_BASE}/api/image/${selected.id}?t=${Date.now()}`;
  }, [selected?.id]);

  async function fetchLatestAndHistory() {
    try {
      const r1 = await fetch(`${API_BASE}/api/latest`);
      const j1 = await r1.json();
      if (j1?.ok && j1.record) {
        setLatest(j1.record);
        setRoi(j1.record.roi);
        if (!selectedId) setSelectedId(j1.record.id);
      }

      const r2 = await fetch(`${API_BASE}/api/history?limit=200`);
      const j2 = await r2.json();
      if (j2?.ok && Array.isArray(j2.records)) {
        setHistory(j2.records);
      }
    } catch (e) {
      console.error(e);
    }
  }

  useEffect(() => {
    fetchLatestAndHistory();
    const id = window.setInterval(fetchLatestAndHistory, 1000);
    return () => window.clearInterval(id);
  }, [selectedId]);

  async function pushRoi(newRoi: [number, number, number, number]) {
    const r = normalizeRoi(newRoi);
    setRoi(r);
    try {
      await fetch(`${API_BASE}/api/roi`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ roi: r }),
      });
    } catch (e) {
      console.error(e);
    }
  }

  function getNormXY(ev: React.MouseEvent) {
    const img = imgRef.current;
    if (!img) return null;

    const rect = img.getBoundingClientRect();
    const x = (ev.clientX - rect.left) / rect.width;
    const y = (ev.clientY - rect.top) / rect.height;

    return { x: clamp01(x), y: clamp01(y) };
  }

  function onMouseDown(ev: React.MouseEvent) {
    const p = getNormXY(ev);
    if (!p) return;
    setDragging(true);
    dragStart.current = { x: p.x, y: p.y };
    pushRoi([p.x, p.y, p.x + 0.001, p.y + 0.001]);
  }

  function onMouseMove(ev: React.MouseEvent) {
    if (!dragging) return;
    const start = dragStart.current;
    const p = getNormXY(ev);
    if (!start || !p) return;
    pushRoi([start.x, start.y, p.x, p.y]);
  }

  function onMouseUp() {
    setDragging(false);
    dragStart.current = null;
  }

  async function onSave() {
    if (!selected?.id) return;
    await fetch(`${API_BASE}/api/save/${selected.id}`, { method: "POST" });
    alert("Saved to data/saved/");
  }

  async function setSourceWebcam() {
    await fetch(`${API_BASE}/api/source`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source: "webcam", webcam_index: 0 }),
    });
  }

  async function setSourceDemo() {
    const folder = prompt("Demo folder path (e.g. ./data/demo_images):", "./data/demo_images");
    if (!folder) return;

    await fetch(`${API_BASE}/api/source`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source: "demo", demo_folder: folder, demo_interval_seconds: 5 }),
    });
  }

  return (
    <div style={{ border: "1px solid #ddd", borderRadius: 12, padding: 12 }}>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 12 }}>
        <div>
          <div style={{ fontSize: 18, fontWeight: 700 }}>Heatmap Monitor</div>
          <div style={{ fontSize: 12, color: "#666" }}>
            Drag on image to set ROI. Updates ~1/sec.
          </div>
        </div>

        <div style={{ display: "flex", gap: 8 }}>
          <button onClick={setSourceWebcam}>Webcam</button>
          <button onClick={setSourceDemo}>Demo</button>
          <button onClick={onSave} disabled={!selected?.id}>Save selected</button>
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 300px", gap: 12 }}>
        <div
          style={{ position: "relative" }}
          onMouseDown={onMouseDown}
          onMouseMove={onMouseMove}
          onMouseUp={onMouseUp}
          onMouseLeave={onMouseUp}
        >
          {selectedImageUrl ? (
            <img
              ref={imgRef}
              src={selectedImageUrl}
              alt="Heatmap"
              style={{ width: "100%", display: "block" }}
              draggable={false}
            />
          ) : (
            <div>No image yet...</div>
          )}

          <div
            style={{
              position: "absolute",
              left: `${roi[0] * 100}%`,
              top: `${roi[1] * 100}%`,
              width: `${(roi[2] - roi[0]) * 100}%`,
              height: `${(roi[3] - roi[1]) * 100}%`,
              border: "2px solid #00bcd4",
              pointerEvents: "none",
            }}
          />
        </div>

        <div style={{ maxHeight: 500, overflowY: "auto" }}>
          {history.map(h => (
            <button
              key={h.id}
              onClick={() => setSelectedId(h.id)}
              style={{
                width: "100%",
                marginBottom: 6,
                padding: 8,
                textAlign: "left",
                border: selected?.id === h.id ? "2px solid #00bcd4" : "1px solid #ddd",
                borderRadius: 8,
              }}
            >
              <div>ROI: {h.count_roi}</div>
              <div style={{ fontSize: 11 }}>
                {new Date(h.ts_ms).toLocaleTimeString()}
              </div>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}