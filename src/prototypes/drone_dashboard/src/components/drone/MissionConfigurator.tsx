import React, { useMemo, useState, useCallback, useEffect } from "react";
import {
  MapContainer,
  TileLayer,
  Marker,
  Popup,
  Polyline,
  useMapEvents,
  useMap,
} from "react-leaflet";
import L from "leaflet";

type WaypointType = "waypoint" | "takeoff" | "land";

type Waypoint = {
  id: string;
  lat: number;
  lon: number;
  alt: number; // meters (relative)
  speed: number; // m/s (speed from this WP to the next)
  type: WaypointType;
};

type Props = {
  isOpen: boolean;
  onClose: () => void;
  tileUrl: string;
  center: { latitude: number; longitude: number };
  defaultAlt?: number;

  apiBaseUrl: string; // e.g. http://10.42.0.1:8000
};

function ClickToAdd({ onAdd }: { onAdd: (lat: number, lon: number) => void }) {
  useMapEvents({
    click(e) {
      onAdd(e.latlng.lat, e.latlng.lng);
    },
  });
  return null;
}

// NEW: keeps the mission map centered on the latest drone position when the modal opens
function RecenterOnOpen({
  isOpen,
  center,
  zoom,
}: {
  isOpen: boolean;
  center: [number, number];
  zoom: number;
}) {
  const map = useMap();

  // Only recenter the map the first time the modal is opened
  const hasCenteredRef = React.useRef(false);
  useEffect(() => {
    if (!isOpen) {
      hasCenteredRef.current = false;
      return;
    }
    if (hasCenteredRef.current) return;

    // Guard against bad/default coordinates if your telemetry hasn’t arrived yet
    const [lat, lon] = center;
    if (!Number.isFinite(lat) || !Number.isFinite(lon)) return;
    if (Math.abs(lat) < 0.0001 && Math.abs(lon) < 0.0001) return;

    map.setView(center, zoom, { animate: false });
    setTimeout(() => map.invalidateSize(), 0);
    hasCenteredRef.current = true;
  }, [isOpen, center[0], center[1], zoom, map]);

  return null;
}

function waypointIcon(index: number) {
  const label = String(index + 1);

  return L.divIcon({
    className: "",
    html: `
      <div style="
        width: 34px; height: 34px;
        border-radius: 9999px;
        border: 2px solid rgba(56, 189, 248, 0.9);
        background: rgba(10, 15, 25, 0.85);
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 14px;
        color: rgba(56, 189, 248, 1);
        box-shadow: 0 0 10px rgba(56, 189, 248, 0.25);
      ">${label}</div>
    `,
    iconSize: [34, 34],
    iconAnchor: [17, 34],
  });
}
function droneIcon() {
  return L.divIcon({
    className: "",
    html: `
      <div style="
        width: 22px; height: 22px;
        border-radius: 9999px;
        border: 2px solid rgba(34, 197, 94, 0.95);
        background: rgba(10, 15, 25, 0.90);
        box-shadow: 0 0 12px rgba(34, 197, 94, 0.35);
      "></div>
    `,
    iconSize: [22, 22],
    iconAnchor: [11, 11], // center of dot
  });
}

export default function MissionConfigurator({
  isOpen,
  onClose,
  tileUrl,
  center,
  defaultAlt = 10,
  apiBaseUrl,
}: Props) {
  const [waypoints, setWaypoints] = useState<Waypoint[]>([]);
  const [manualLat, setManualLat] = useState("");
  const [manualLon, setManualLon] = useState("");
  const [manualAlt, setManualAlt] = useState(String(defaultAlt));
  const [manualSpeed, setManualSpeed] = useState("1");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<string>("");

  const parsed = Number(manualSpeed);
  const fallbackSpeed = Number.isFinite(parsed) && parsed > 0 ? parsed : 1;

  const parsedAlt = Number(manualAlt);
  const fallbackAlt = Number.isFinite(parsedAlt) ? parsedAlt : defaultAlt;

  const centerTuple: [number, number] = useMemo(
    () => [center.latitude, center.longitude],
    [center.latitude, center.longitude],
  );

  const addWaypoint = useCallback(
    (
      lat: number,
      lon: number,
      alt?: number,
      speed?: number,
      type: WaypointType = "waypoint",
    ) => {
      const wp: Waypoint = {
        id: `wp-${Date.now()}-${Math.random().toString(16).slice(2)}`,
        lat,
        lon,
        alt: alt ?? defaultAlt,
        speed: speed ?? fallbackSpeed,
        type,
      };
      setWaypoints((prev) => [...prev, wp]);
    },
    [defaultAlt, fallbackSpeed],
  );

  const addManual = useCallback(() => {
    const lat = Number(manualLat);
    const lon = Number(manualLon);
    const alt = Number(manualAlt);
    const speed = Number(manualSpeed);

    if (
      !Number.isFinite(lat) ||
      !Number.isFinite(lon) ||
      !Number.isFinite(alt)
    ) {
      alert("Please enter valid numeric lat/lon/alt.");
      return;
    }
    if (!Number.isFinite(speed) || speed <= 0) {
      alert("Please enter a valid speed (m/s).");
      return;
    }

    addWaypoint(lat, lon, alt, speed);

    setManualLat("");
    setManualLon("");
  }, [manualLat, manualLon, manualAlt, manualSpeed, addWaypoint]);

  const addTakeoff = useCallback(() => {
    const lat = center.latitude;
    const lon = center.longitude;
    if (
      !Number.isFinite(lat) ||
      !Number.isFinite(lon) ||
      (Math.abs(lat) < 0.0001 && Math.abs(lon) < 0.0001)
    ) {
      alert("No valid drone GPS position available.");
      return;
    }
    const wp: Waypoint = {
      id: `wp-${Date.now()}-${Math.random().toString(16).slice(2)}`,
      lat,
      lon,
      alt: fallbackAlt,
      speed: fallbackSpeed,
      type: "takeoff",
    };
    setWaypoints((prev) => [wp, ...prev]);
  }, [center.latitude, center.longitude, fallbackAlt, fallbackSpeed]);

  const addLand = useCallback(() => {
    const lat = center.latitude;
    const lon = center.longitude;
    if (
      !Number.isFinite(lat) ||
      !Number.isFinite(lon) ||
      (Math.abs(lat) < 0.0001 && Math.abs(lon) < 0.0001)
    ) {
      alert("No valid drone GPS position available.");
      return;
    }
    const wp: Waypoint = {
      id: `wp-${Date.now()}-${Math.random().toString(16).slice(2)}`,
      lat,
      lon,
      alt: 0,
      speed: fallbackSpeed,
      type: "land",
    };
    setWaypoints((prev) => [...prev, wp]);
  }, [center.latitude, center.longitude, fallbackSpeed]);

  const removeWaypoint = useCallback((id: string) => {
    setWaypoints((prev) => prev.filter((w) => w.id !== id));
  }, []);

  const clearAll = useCallback(() => setWaypoints([]), []);

  const missionPayload = useMemo(() => {
    return {
      frame: "GLOBAL_RELATIVE_ALT",
      defaultAlt: defaultAlt,
      waypoints: waypoints.map((w, idx) => ({
        seq: idx,
        lat: w.lat,
        lon: w.lon,
        alt: w.alt,
        hold: 0,
        acceptanceRadius: 0,
        speed: w.speed,
        type: w.type ?? "waypoint",
      })),
    };
  }, [waypoints, defaultAlt]);

  async function post(path: string, body?: any) {
    const res = await fetch(`${apiBaseUrl}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: body ? JSON.stringify(body) : undefined,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok || data?.ok === false)
      throw new Error(data?.error || `HTTP ${res.status}`);
    return data;
  }

  const onUpload = async () => {
    setBusy(true);
    setStatus("Uploading mission…");
    try {
      const out = await post("/mission/upload", missionPayload);
      setStatus(
        `Upload OK. Items: ${out.count ?? missionPayload.waypoints.length}`,
      );
    } catch (e: any) {
      setStatus(`Upload failed: ${e?.message || e}`);
    } finally {
      setBusy(false);
    }
  };

  const onStart = async () => {
    setBusy(true);
    setStatus("Starting mission…");
    try {
      await post("/mission/start");
      setStatus("Mission started (AUTO).");
    } catch (e: any) {
      setStatus(`Start failed: ${e?.message || e}`);
    } finally {
      setBusy(false);
    }
  };

  const onPause = async () => {
    setBusy(true);
    setStatus("Pausing mission…");
    try {
      await post("/mission/pause");
      setStatus("Mission paused (LOITER).");
    } catch (e: any) {
      setStatus(`Pause failed: ${e?.message || e}`);
    } finally {
      setBusy(false);
    }
  };

  const onClear = async () => {
    setBusy(true);
    setStatus("Clearing mission…");
    try {
      await post("/mission/clear");
      setStatus("Mission cleared.");
    } catch (e: any) {
      setStatus(`Clear failed: ${e?.message || e}`);
    } finally {
      setBusy(false);
    }
  };

  const onPull = async () => {
    setBusy(true);
    setStatus("Pulling mission from Pixhawk…");
    try {
      const res = await fetch(`${apiBaseUrl}/mission/download`);
      const data = await res.json().catch(() => ({}));
      if (!res.ok || data?.ok === false) {
        throw new Error(data?.error || data?.detail || `HTTP ${res.status}`);
      }

      const pulledWps: Waypoint[] = (data.waypoints ?? []).map((w: any) => ({
        id: `wp-${Date.now()}-${Math.random().toString(16).slice(2)}`,
        lat: w.lat,
        lon: w.lon,
        alt: w.alt ?? defaultAlt,
        speed: w.speed > 0 ? w.speed : fallbackSpeed,
        type: (w.type as WaypointType) ?? "waypoint",
      }));

      setWaypoints(pulledWps);

      if (pulledWps.length > 0) {
        setManualAlt(String(pulledWps[0].alt));
        setManualSpeed(String(pulledWps[0].speed));
      }

      setStatus(
        `Pulled ${pulledWps.length} waypoint(s) from Pixhawk (${data.total_on_fc ?? "?"} total on FC).`,
      );
    } catch (e: any) {
      setStatus(`Pull failed: ${e?.message || e}`);
    } finally {
      setBusy(false);
    }
  };

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 pointer-events-auto">
      {/* Backdrop */}
      <div className="absolute inset-0 bg-black/60" onClick={onClose} />

      {/* Modal */}
      <div className="absolute inset-0 p-3 sm:p-6 flex items-center justify-center">
        <div className="hud-border bg-card/80 backdrop-blur-md rounded-2xl w-[min(96vw,1200px)] h-[min(92vh,820px)] overflow-hidden flex flex-col">
          {/* Header */}
          <div className="flex items-center justify-between px-4 py-3 border-b border-border/40">
            <div>
              <div className="text-sm tracking-widest uppercase text-muted-foreground">
                Mission Configurator
              </div>
              <div className="text-xs text-muted-foreground mt-1">
                Click on the map to add waypoints, or enter them manually.
              </div>
            </div>

            <button
              type="button"
              onClick={onClose}
              className="bg-card/50 hover:bg-card/70 transition rounded-lg hud-border px-3 py-2 text-xs tracking-widest uppercase"
            >
              Close
            </button>
          </div>

          {/* Body */}
          <div className="flex-1 grid grid-cols-1 lg:grid-cols-3 gap-3 p-3">
            {/* Map (2/3 on large screens) */}
            <div className="lg:col-span-2 hud-border bg-background/30 rounded-xl overflow-hidden">
              <MapContainer
                center={centerTuple}
                zoom={17}
                style={{ width: "100%", height: "100%" }}
              >
                {/* NEW: recenter when opened */}
                <RecenterOnOpen
                  isOpen={isOpen}
                  center={centerTuple}
                  zoom={17}
                />

                <ClickToAdd
                  onAdd={(lat, lon) =>
                    addWaypoint(lat, lon, fallbackAlt, fallbackSpeed)
                  }
                />
                <TileLayer url={tileUrl} noWrap />

                {Number.isFinite(centerTuple[0]) &&
                  Number.isFinite(centerTuple[1]) &&
                  !(
                    Math.abs(centerTuple[0]) < 0.0001 &&
                    Math.abs(centerTuple[1]) < 0.0001
                  ) && (
                    <Marker position={centerTuple} icon={droneIcon()}>
                      <Popup>
                        <div style={{ fontSize: 12 }}>
                          <div>
                            <b>Drone (current)</b>
                          </div>
                          <div>
                            {centerTuple[0].toFixed(6)},{" "}
                            {centerTuple[1].toFixed(6)}
                          </div>
                        </div>
                      </Popup>
                    </Marker>
                  )}

                {waypoints.length >= 2 && (
                  <Polyline
                    positions={waypoints.map(
                      (w) => [w.lat, w.lon] as [number, number],
                    )}
                  />
                )}

                {waypoints.map((w, i) => (
                  <Marker
                    key={w.id}
                    position={[w.lat, w.lon]}
                    icon={waypointIcon(i)}
                  >
                    <Popup>
                      <div style={{ fontSize: 12 }}>
                        <div>
                          <b>
                            {w.type === "takeoff"
                              ? `Takeoff (${i + 1})`
                              : w.type === "land"
                                ? `RTL + Land (${i + 1})`
                                : `Waypoint ${i + 1}`}
                          </b>
                        </div>
                        <div>
                          {w.lat.toFixed(6)}, {w.lon.toFixed(6)}
                        </div>
                        <div>Alt: {w.alt.toFixed(1)} m</div>
                        <div>Speed: {w.speed.toFixed(1)} m/s</div>
                      </div>
                    </Popup>
                  </Marker>
                ))}
              </MapContainer>
            </div>

            {/* Right panel */}
            <div className="flex flex-col gap-3">
              {/* Manual entry */}
              <div className="hud-border bg-background/30 rounded-xl p-3">
                <div className="text-xs tracking-widest uppercase text-muted-foreground mb-2">
                  Add waypoint (manual)
                </div>

                <div className="grid grid-cols-4 gap-2">
                  <div className="flex flex-col gap-1">
                    <label className="text-[10px] tracking-wider uppercase text-muted-foreground">
                      Latitude
                    </label>
                    <input
                      className="bg-background/40 hud-border rounded-md px-2 py-2 text-sm"
                      placeholder="Lat"
                      value={manualLat}
                      onChange={(e) => setManualLat(e.target.value)}
                    />
                  </div>
                  <div className="flex flex-col gap-1">
                    <label className="text-[10px] tracking-wider uppercase text-muted-foreground">
                      Longitude
                    </label>
                    <input
                      className="bg-background/40 hud-border rounded-md px-2 py-2 text-sm"
                      placeholder="Lon"
                      value={manualLon}
                      onChange={(e) => setManualLon(e.target.value)}
                    />
                  </div>
                  <div className="flex flex-col gap-1">
                    <label className="text-[10px] tracking-wider uppercase text-muted-foreground">
                      Alt (m)
                    </label>
                    <input
                      className="bg-background/40 hud-border rounded-md px-2 py-2 text-sm"
                      placeholder="Alt(m)"
                      value={manualAlt}
                      onChange={(e) => setManualAlt(e.target.value)}
                    />
                  </div>
                  <div className="flex flex-col gap-1">
                    <label className="text-[10px] tracking-wider uppercase text-muted-foreground">
                      Speed (m/s)
                    </label>
                    <input
                      className="bg-background/40 hud-border rounded-md px-2 py-2 text-sm"
                      placeholder="Speed(m/s)"
                      value={manualSpeed}
                      onChange={(e) => setManualSpeed(e.target.value)}
                    />
                  </div>
                </div>

                <button
                  type="button"
                  onClick={addManual}
                  className="mt-2 w-full bg-card/50 hover:bg-card/70 transition rounded-lg hud-border px-3 py-2 text-xs tracking-widest uppercase"
                >
                  Add
                </button>

                <div className="grid grid-cols-2 gap-2 mt-2">
                  <button
                    type="button"
                    onClick={addTakeoff}
                    className="bg-emerald-900/40 hover:bg-emerald-800/50 transition rounded-lg hud-border px-3 py-2 text-xs tracking-widest uppercase text-emerald-300"
                  >
                    + Takeoff
                  </button>
                  <button
                    type="button"
                    onClick={addLand}
                    className="bg-amber-900/40 hover:bg-amber-800/50 transition rounded-lg hud-border px-3 py-2 text-xs tracking-widest uppercase text-amber-300"
                  >
                    + RTL &amp; Land
                  </button>
                </div>
              </div>

              {/* Waypoint list */}
              <div className="hud-border bg-background/30 rounded-xl p-3 flex-1 overflow-hidden">
                <div className="flex items-center justify-between mb-2">
                  <div className="text-xs tracking-widest uppercase text-muted-foreground">
                    Waypoints ({waypoints.length})
                  </div>
                  <button
                    type="button"
                    onClick={clearAll}
                    className="text-xs tracking-widest uppercase text-muted-foreground hover:text-foreground"
                  >
                    Clear
                  </button>
                </div>

                <div className="space-y-2 overflow-auto max-h-[38vh] pr-1">
                  {waypoints.length === 0 ? (
                    <div className="text-sm text-muted-foreground">
                      No waypoints yet. Click on the map to add.
                    </div>
                  ) : (
                    waypoints.map((w, idx) => (
                      <div
                        key={w.id}
                        className="hud-border rounded-lg bg-background/40 p-2"
                      >
                        <div className="flex justify-between text-xs text-muted-foreground">
                          <span>
                            {w.type === "takeoff"
                              ? `TAKEOFF (${idx + 1})`
                              : w.type === "land"
                                ? `RTL + LAND (${idx + 1})`
                                : `WP ${idx + 1}`}
                          </span>
                          <button
                            className="hover:text-foreground"
                            onClick={() => removeWaypoint(w.id)}
                            type="button"
                          >
                            Remove
                          </button>
                        </div>
                        <div className="mt-1 font-mono text-sm">
                          {w.lat.toFixed(6)}, {w.lon.toFixed(6)}
                        </div>
                        <div className="text-xs text-muted-foreground">
                          Alt: {w.alt.toFixed(1)} m • Speed:{" "}
                          {w.speed.toFixed(1)} m/s
                        </div>
                      </div>
                    ))
                  )}
                </div>
              </div>

              {/* Mission controls */}
              <div className="hud-border bg-background/30 rounded-xl p-3">
                <div className="text-xs tracking-widest uppercase text-muted-foreground mb-2">
                  Mission controls
                </div>

                <div className="grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    disabled={busy || waypoints.length === 0}
                    className="bg-card/50 hover:bg-card/70 transition rounded-lg hud-border px-3 py-2 text-xs tracking-widest uppercase disabled:opacity-50"
                    onClick={onUpload}
                  >
                    Upload
                  </button>

                  <button
                    type="button"
                    disabled={busy}
                    className="bg-card/50 hover:bg-card/70 transition rounded-lg hud-border px-3 py-2 text-xs tracking-widest uppercase disabled:opacity-50"
                    onClick={onPull}
                  >
                    Pull from Pixhawk
                  </button>

                  <button
                    type="button"
                    disabled={busy}
                    className="bg-card/50 hover:bg-card/70 transition rounded-lg hud-border px-3 py-2 text-xs tracking-widest uppercase disabled:opacity-50"
                    onClick={onStart}
                  >
                    Start
                  </button>

                  <button
                    type="button"
                    disabled={busy}
                    className="bg-card/50 hover:bg-card/70 transition rounded-lg hud-border px-3 py-2 text-xs tracking-widest uppercase disabled:opacity-50"
                    onClick={onPause}
                  >
                    Pause
                  </button>

                  <button
                    type="button"
                    disabled={busy}
                    className="bg-card/50 hover:bg-card/70 transition rounded-lg hud-border px-3 py-2 text-xs tracking-widest uppercase disabled:opacity-50"
                    onClick={onClear}
                  >
                    Clear on Pixhawk
                  </button>
                </div>

                <div className="mt-2 text-[11px] text-muted-foreground">
                  {status || "Ready."}
                </div>
              </div>
            </div>
          </div>

          {/* Footer */}
          <div className="px-4 py-3 border-t border-border/40 text-xs text-muted-foreground"></div>
        </div>
      </div>
    </div>
  );
}
