import React, { useMemo, useState, useCallback } from "react";
import { MapContainer, TileLayer, Marker, Popup, Polyline, useMapEvents } from "react-leaflet";
import L from "leaflet";

type Waypoint = {
  id: string;
  lat: number;
  lon: number;
  alt: number; // meters (relative)
};

type Props = {
  isOpen: boolean;
  onClose: () => void;

  // use your existing tile server
  tileUrl: string;

  // start the map near current drone position
  center: { latitude: number; longitude: number };

  // initial default altitude
  defaultAlt?: number;
};

function ClickToAdd({
  onAdd,
}: {
  onAdd: (lat: number, lon: number) => void;
}) {
  useMapEvents({
    click(e) {
      onAdd(e.latlng.lat, e.latlng.lng);
    },
  });
  return null;
}

function waypointIcon(index: number) {
  // index is 0-based; display 1-based
  const label = String(index + 1);

  return L.divIcon({
    className: "", // important: prevents default leaflet styles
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
    iconAnchor: [17, 34], // bottom center sits on the point
  });
}

export default function MissionConfigurator({
  isOpen,
  onClose,
  tileUrl,
  center,
  defaultAlt = 10,
}: Props) {
  const [waypoints, setWaypoints] = useState<Waypoint[]>([]);
  const [manualLat, setManualLat] = useState("");
  const [manualLon, setManualLon] = useState("");
  const [manualAlt, setManualAlt] = useState(String(defaultAlt));

  const centerTuple: [number, number] = useMemo(
    () => [center.latitude, center.longitude],
    [center.latitude, center.longitude]
  );

  const addWaypoint = useCallback(
    (lat: number, lon: number, alt?: number) => {
      const wp: Waypoint = {
        id: `wp-${Date.now()}-${Math.random().toString(16).slice(2)}`,
        lat,
        lon,
        alt: alt ?? defaultAlt,
      };
      setWaypoints((prev) => [...prev, wp]);
    },
    [defaultAlt]
  );

  const addManual = useCallback(() => {
    const lat = Number(manualLat);
    const lon = Number(manualLon);
    const alt = Number(manualAlt);

    if (!Number.isFinite(lat) || !Number.isFinite(lon) || !Number.isFinite(alt)) {
      alert("Please enter valid numeric lat/lon/alt.");
      return;
    }
    addWaypoint(lat, lon, alt);
    setManualLat("");
    setManualLon("");
  }, [manualLat, manualLon, manualAlt, addWaypoint]);

  const removeWaypoint = useCallback((id: string) => {
    setWaypoints((prev) => prev.filter((w) => w.id !== id));
  }, []);

  const clearAll = useCallback(() => setWaypoints([]), []);

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 pointer-events-auto">
      {/* Backdrop */}
      <div
        className="absolute inset-0 bg-black/60"
        onClick={onClose}
      />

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
                <ClickToAdd
                  onAdd={(lat, lon) => addWaypoint(lat, lon)}
                />
                <TileLayer url={tileUrl} noWrap />
                {waypoints.length >= 2 && (
                  <Polyline
                    positions={waypoints.map((w) => [w.lat, w.lon] as [number, number])}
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
                        <div><b>Waypoint {i + 1}</b></div>
                        <div>{w.lat.toFixed(6)}, {w.lon.toFixed(6)}</div>
                        <div>Alt: {w.alt.toFixed(1)} m</div>
                      </div>
                    </Popup>
                  </Marker>
                ))}
              </MapContainer>
            </div>

            {/* Right panel: params + list + placeholder controls */}
            <div className="flex flex-col gap-3">
              {/* Manual entry */}
              <div className="hud-border bg-background/30 rounded-xl p-3">
                <div className="text-xs tracking-widest uppercase text-muted-foreground mb-2">
                  Add waypoint (manual)
                </div>

                <div className="grid grid-cols-3 gap-2">
                  <input
                    className="bg-background/40 hud-border rounded-md px-2 py-2 text-sm"
                    placeholder="Lat"
                    value={manualLat}
                    onChange={(e) => setManualLat(e.target.value)}
                  />
                  <input
                    className="bg-background/40 hud-border rounded-md px-2 py-2 text-sm"
                    placeholder="Lon"
                    value={manualLon}
                    onChange={(e) => setManualLon(e.target.value)}
                  />
                  <input
                    className="bg-background/40 hud-border rounded-md px-2 py-2 text-sm"
                    placeholder="Alt(m)"
                    value={manualAlt}
                    onChange={(e) => setManualAlt(e.target.value)}
                  />
                </div>

                <button
                  type="button"
                  onClick={addManual}
                  className="mt-2 w-full bg-card/50 hover:bg-card/70 transition rounded-lg hud-border px-3 py-2 text-xs tracking-widest uppercase"
                >
                  Add
                </button>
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
                      <div key={w.id} className="hud-border rounded-lg bg-background/40 p-2">
                        <div className="flex justify-between text-xs text-muted-foreground">
                          <span>WP {idx + 1}</span>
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
                          Alt: {w.alt.toFixed(1)} m
                        </div>
                      </div>
                    ))
                  )}
                </div>
              </div>

              {/* Placeholder mission controls */}
              <div className="hud-border bg-background/30 rounded-xl p-3">
                <div className="text-xs tracking-widest uppercase text-muted-foreground mb-2">
                  Mission controls
                </div>

                <div className="grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    className="bg-card/50 hover:bg-card/70 transition rounded-lg hud-border px-3 py-2 text-xs tracking-widest uppercase"
                    onClick={() => console.log("TODO: Upload mission", waypoints)}
                  >
                    Upload
                  </button>
                  <button
                    type="button"
                    className="bg-card/50 hover:bg-card/70 transition rounded-lg hud-border px-3 py-2 text-xs tracking-widest uppercase"
                    onClick={() => console.log("TODO: Start mission")}
                  >
                    Start
                  </button>
                  <button
                    type="button"
                    className="bg-card/50 hover:bg-card/70 transition rounded-lg hud-border px-3 py-2 text-xs tracking-widest uppercase"
                    onClick={() => console.log("TODO: Pause mission")}
                  >
                    Pause
                  </button>
                  <button
                    type="button"
                    className="bg-card/50 hover:bg-card/70 transition rounded-lg hud-border px-3 py-2 text-xs tracking-widest uppercase"
                    onClick={() => console.log("TODO: Clear on vehicle")}
                  >
                    Clear on Pixhawk
                  </button>
                </div>

                <div className="mt-2 text-[11px] text-muted-foreground">
                  Next step: wire these buttons to /mission/upload, /mission/start, /mission/clear.
                </div>
              </div>
            </div>
          </div>

          {/* Footer */}
          <div className="px-4 py-3 border-t border-border/40 text-xs text-muted-foreground">
          </div>
        </div>
      </div>
    </div>
  );
};
