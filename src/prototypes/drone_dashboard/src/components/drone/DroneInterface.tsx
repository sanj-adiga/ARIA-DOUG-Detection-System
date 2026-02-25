import React, { useState, useEffect, useCallback, useMemo } from "react";
import CameraFeed from "./CameraFeed";
import OfflineDroneMap from "./OfflineDroneMap";
import MissionConfigurator from "./MissionConfigurator";

import { Radio } from "lucide-react";

interface GpsPing {
  id: string;
  latitude: number;
  longitude: number;
  timestamp: Date;
  altitude?: number;
}

interface TelemetryResponse {
  altitude: number | null;
  armed: boolean | null;
  mission_current: number | null;
  mode: string | null;
  mode_id: number | null;

  attitude: {
    pitch: number | null;
    roll: number | null;
    yaw: number | null;
  };

  battery: {
    current: number | null;
    voltage: number | null;
  };

  currentPosition: { latitude: number; longitude: number } | null;

  gps: {
    fix_type: number | null;
    satellites: number | null;
  };

  link: {
    connected: boolean;
    lastError: string | null;
    lastHeartbeat: number | null;
    lastUpdate: number | null;
  };

  source: string;

  gpsPings: {
    id: string;
    latitude: number;
    longitude: number;
    timestamp: number | string;
    altitude?: number;
  }[];

}

interface ManualMarker {
  id: string;
  latitude: number;
  longitude: number;
  timestamp: Date;
}

const TELEMETRY_URL = "http://10.42.0.1:8000/telemetry"; //pi url
//const TELEMETRY_URL = "http://10.0.0.191:8000/telemetry"; //pc url
//const COMMAND_BASE_URL = "http://10.0.0.191:8000";
const COMMAND_BASE_URL = "http://10.42.0.1:8000";

const TILE_URL = "http://10.42.0.1:8000/tiles/{z}/{x}/{y}.png";

const SMS_TO_NUMBER = "TBA";
function Row({
  label,
  value,
  valueClassName = "",
}: {
  label: string;
  value: React.ReactNode;
  valueClassName?: string;
}) {
  return (
    <div className="flex justify-between gap-3">
      <span className="text-foreground/80">{label}</span>
      <span className={`font-mono text-right truncate ${valueClassName}`}>
        {value}
      </span>
    </div>
  );
}

const DroneInterface: React.FC = () => {
  const [isConnected, setIsConnected] = useState(true);
  const [cameraMode, setCameraMode] = useState<"raw" | "boxes">("raw");
  const [manualMarkers, setManualMarkers] = useState<ManualMarker[]>([]);
  const [missionOpen, setMissionOpen] = useState(false);

  const [currentPosition, setCurrentPosition] = useState({
    latitude: 43.00896,
    longitude: -81.27432,
  });

  const [gpsPings, setGpsPings] = useState<GpsPing[]>([]);
  const [selectedPingId, setSelectedPingId] = useState<string>("");
  const [telemetry, setTelemetry] = useState<TelemetryResponse | null>(null);

  //coloring depending on the status of some telemetry
  const linkConnected = telemetry?.link?.connected === true;

  const linkText = linkConnected ? "CONNECTED" : "DISCONNECTED";

  const linkClass = linkConnected
    ? "text-green-400 font-semibold"
    : "text-red-400 font-semibold";

  const armed = telemetry?.armed === true;

  const armedText =
    telemetry?.armed == null ? "—" : armed ? "YES" : "NO";

  const armedClass =
    telemetry?.armed == null
      ? ""
      : armed
        ? "text-green-400 font-semibold"
        : "text-orange-400 font-semibold";


  const sendCommand = useCallback(async (path: string, body?: any) => {
    const res = await fetch(`${COMMAND_BASE_URL}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: body ? JSON.stringify(body) : undefined,
    });

    const data = await res.json().catch(() => ({}));

    if (!res.ok || data?.ok === false) {
      throw new Error(data?.error || `HTTP ${res.status}`);
    }

    return data;
  }, []);

  const commandMap: Record<string, () => Promise<any>> = {
    ARM: () => sendCommand("/command/arm"),
    DISARM: () => sendCommand("/command/disarm"),
    LOITER: () => sendCommand("/command/mode", { mode: "LOITER" }),
    "ALT HOLD": () => sendCommand("/command/mode", { mode: "ALT_HOLD" }),
    RTL: () => sendCommand("/command/mode", { mode: "RTL" }),
    LAND: () => sendCommand("/command/mode", { mode: "LAND" }),
    // Only keep these if your server has them:
    // TAKEOFF: () => sendCommand("/command/takeoff", { alt: 2.0 }),
    // KILL: () => sendCommand("/command/kill"),
  };

  // -------- Telemetry polling --------
  useEffect(() => {
    const interval = setInterval(async () => {
      try {
        const res = await fetch(TELEMETRY_URL, { cache: "no-store" });
        if (!res.ok) {
          console.error("Telemetry HTTP error:", res.status);
          setIsConnected(false);
          return;
        }

        const data: TelemetryResponse = await res.json();
        setTelemetry(data);
        setIsConnected(data.link?.connected ?? true);

        if (data.currentPosition) {
          setCurrentPosition({
            latitude: data.currentPosition.latitude,
            longitude: data.currentPosition.longitude,
          });
        }

        const mappedPings: GpsPing[] = data.gpsPings.map((p) => ({
          id: p.id,
          latitude: p.latitude,
          longitude: p.longitude,
          timestamp:
            typeof p.timestamp === "number"
              ? new Date(p.timestamp * 1000)
              : new Date(p.timestamp),
          altitude: p.altitude,
        }));

        setGpsPings(mappedPings);

        if (
          mappedPings.length > 0 &&
          !mappedPings.find((p) => p.id === selectedPingId)
        ) {
          setSelectedPingId(mappedPings[mappedPings.length - 1].id);
        }
      } catch (err) {
        console.error("Error fetching telemetry:", err);
        setIsConnected(false);
      }
    }, 1000);

    return () => clearInterval(interval);
  }, [selectedPingId]);

  // -------- Marker actions --------
  const coordText = useCallback(() => {
    const lat = currentPosition.latitude.toFixed(6);
    const lng = currentPosition.longitude.toFixed(6);
    // Include a Google Maps link (helpful if the phone has internet later)
    return `Drone marker\nLat: ${lat}\nLng: ${lng}\nhttps://maps.google.com/?q=${lat},${lng}`;
  }, [currentPosition.latitude, currentPosition.longitude]);

  const dropMarker = useCallback(() => {
    const id = `m-${Date.now()}`;
    setManualMarkers((prev) => [
      {
        id,
        latitude: currentPosition.latitude,
        longitude: currentPosition.longitude,
        timestamp: new Date(),
      },
      ...prev,
    ]);
  }, [currentPosition.latitude, currentPosition.longitude]);

  const copyCoords = useCallback(async () => {
    const text = coordText();
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      window.prompt("Copy coordinates:", text);
    }
  }, [coordText]);

  const smsHref = useMemo(() => {
    const body = encodeURIComponent(coordText());
    // NOTE: best on phone browsers (Safari/Chrome). Opens SMS app.
    return `sms:${SMS_TO_NUMBER}?body=${body}`;
  }, [coordText]);

  // Combine telemetry pings + manual markers for display.
  // We keep them separate in the map so we can style them differently.
  const combinedPings: GpsPing[] = useMemo(() => {
    const manualAsPings: GpsPing[] = manualMarkers.map((m) => ({
      id: m.id,
      latitude: m.latitude,
      longitude: m.longitude,
      timestamp: m.timestamp,
    }));
    return [...manualAsPings, ...gpsPings];
  }, [manualMarkers, gpsPings]);

  return (
    <div className="relative h-screen w-screen bg-background overflow-hidden">
      {/* Top header/status bar */}
      <div className="pointer-events-auto absolute top-0 left-0 right-0 p-3 sm:p-4 z-20">
        <div className="flex items-center justify-between gap-3">
          {/* LEFT: title */}
          <div className="bg-card/60 backdrop-blur-sm rounded-lg hud-border px-4 py-3 w-fit shrink-0">
            <h1 className="font-display text-lg sm:text-2xl text-primary glow-text tracking-wider">
              A.R.I.A. and D.O.U.G.
            </h1>
          </div>

          {/* RIGHT: buttons */}
          <div className="flex items-center gap-2 flex-nowrap whitespace-nowrap overflow-x-auto max-w-[70vw]">
            <button
              type="button"
              onClick={() => setMissionOpen(true)}
              className="bg-card/60 backdrop-blur-sm rounded-lg hud-border px-4 py-2.5 text-xs sm:text-sm tracking-wider uppercase"
            >
              Configure Mission
            </button>

            <button
              type="button"
              onClick={dropMarker}
              className="bg-card/60 backdrop-blur-sm rounded-lg hud-border px-4 py-2.5 text-xs sm:text-sm tracking-wider uppercase shrink-0"
            >
              Drop Marker
            </button>

            <button
              type="button"
              onClick={copyCoords}
              className="bg-card/60 backdrop-blur-sm rounded-lg hud-border px-4 py-2.5 text-xs sm:text-sm tracking-wider uppercase shrink-0"
            >
              Copy Coords
            </button>

            <a
              href={smsHref}
              className="bg-card/60 backdrop-blur-sm rounded-lg hud-border px-4 py-2.5 text-xs sm:text-sm tracking-wider uppercase inline-flex items-center shrink-0"
            >
              SMS Coords
            </a>

            <button
              type="button"
              onClick={() => setCameraMode((m) => (m === "raw" ? "boxes" : "raw"))}
              className="bg-card/60 backdrop-blur-sm rounded-lg hud-border px-4 py-2.5 flex items-center gap-3 select-none shrink-0"
              aria-pressed={cameraMode === "boxes"}
            >
              <span className="text-xs sm:text-sm tracking-wider uppercase text-foreground/90">
                ML Boxes
              </span>

              <span
                className={[
                  "relative inline-flex h-7 w-14 items-center rounded-full transition-colors",
                  cameraMode === "boxes" ? "bg-primary/80" : "bg-muted/60",
                ].join(" ")}
              >
                <span
                  className={[
                    "inline-block h-6 w-6 transform rounded-full bg-white shadow transition-transform",
                    cameraMode === "boxes" ? "translate-x-7" : "translate-x-1",
                  ].join(" ")}
                />
              </span>

              <span className="text-[11px] sm:text-xs font-semibold tracking-widest uppercase text-muted-foreground">
                {cameraMode === "boxes" ? "ON" : "OFF"}
              </span>
            </button>
          </div>
        </div>
      </div>

      {/* Main layout: left dashboard + right empty space */}
      <div className="h-full w-full pt-[64px] sm:pt-[72px] p-3 sm:p-4">
        <div className="h-full w-full flex gap-4">
          {/* LEFT COLUMN */}
          <div className="flex flex-col gap-3 pointer-events-auto">
            {/* Drone feed (top-left) */}
            <div
              className="
                hud-border bg-card/30 backdrop-blur-sm rounded-xl overflow-hidden
                w-[min(55vw,830px)]
                h-[min(55vh,480px)]
                min-w-[380px]
                min-h-[255px]
              "
            >
              <CameraFeed className="w-full h-full" mode={cameraMode} />
            </div>

            {/* Under feed: map (half) + telemetry placeholder (half) */}
            <div className="flex gap-3">
              {/* Map: ~half width of feed */}
              <div
                className="
                hud-border bg-card/30 backdrop-blur-sm rounded-xl overflow-hidden
                w-1/2
                h-[min(37vh,315px)]
                min-h-[180px]
              "
              >
                <OfflineDroneMap
                  currentPosition={currentPosition}
                  gpsPings={combinedPings}
                  manualMarkers={manualMarkers}
                  selectedPingId={selectedPingId}
                />
              </div>

              {/* Telemetry ~half width of feed */}
              <div
                className="
                hud-border bg-card/30 backdrop-blur-sm rounded-xl overflow-hidden
                w-1/2
                h-[min(37vh,315px)]
                min-h-[180px]
                p-3
              "
              >
                <div className="text-xs tracking-widest uppercase text-muted-foreground mb-2">
                  Telemetry
                </div>

                {/* Telemetry rows */}
                <div className="space-y-2 text-sm">
                  <Row label="Source" value={telemetry?.source ?? "—"} />
                  <Row label="Link" value={linkText} valueClassName={linkClass} />
                  <Row
                    label="Mode"
                    value={telemetry?.mode ?? "—"}
                    valueClassName="text-yellow-400 font-semibold"
                  />
                  <Row
                    label="Armed"
                    value={armedText}
                    valueClassName={armedClass}
                  />
                  <Row label="Mission Current" value={telemetry?.mission_current ?? "—"} />
                  <Row label="GPS Fix" value={telemetry?.gps?.fix_type ?? "—"} />
                  <Row label="Satellites" value={telemetry?.gps?.satellites ?? "—"} />
                  <Row label="Alt (m)" value={telemetry?.altitude == null ? "—" : telemetry.altitude.toFixed(2)} />
                  <Row
                    label="Roll/Pitch/Yaw"
                    value={
                      telemetry?.attitude?.roll == null
                        ? "—"
                        : `${telemetry.attitude.roll.toFixed(2)} / ${telemetry.attitude.pitch?.toFixed(2) ?? "—"} / ${telemetry.attitude.yaw?.toFixed(2) ?? "—"}`
                    }
                  />
                  <Row
                    label="Battery (V)"
                    value={telemetry?.battery?.voltage == null ? "—" : telemetry.battery.voltage.toFixed(2)}
                  />
                </div>
              </div>
            </div>
          </div>

          {/* RIGHT SIDE (leave as-is / empty space) */}
          {/* RIGHT SIDE: middle panel + far-right logs */}
          <div className="flex-1 pointer-events-auto">
            <div className="h-full w-full grid grid-cols-2 gap-3">
              {/* MIDDLE PANEL (next to left column) */}
              <div className="flex flex-col gap-3">
                {/* Alert window (upper) */}
                <div
                  className="
          hud-border bg-card/30 backdrop-blur-sm rounded-xl overflow-hidden
          h-[min(42vh,360px)]
          min-h-[220px]
          p-3
        "
                >
                  <div className="text-xs tracking-widest uppercase text-muted-foreground mb-2">
                    Alerts
                  </div>

                  {/* Placeholder content */}
                  <div className="h-full rounded-lg bg-background/40 flex items-center justify-center text-muted-foreground">
                    Alert media placeholder (image/video)
                  </div>
                </div>

                {/* Command buttons (lower) */}
                <div
                  className="
          hud-border bg-card/30 backdrop-blur-sm rounded-xl overflow-hidden
          flex-1
          min-h-[220px]
          p-3
        "
                >
                  <div className="text-xs tracking-widest uppercase text-muted-foreground mb-2">
                    Commands
                  </div>

                  {/* Placeholder button grid */}
                  <div className="grid grid-cols-2 gap-2">
                    {[
                      "ARM",
                      "DISARM",
                      "LOITER",
                      "ALT HOLD",
                      "RTL",
                      "LAND",
                      "TAKEOFF",
                      "KILL",
                      "MISSION PAUSE",
                      "MISSION GO"

                    ].map((label) => (
                      <button
                        key={label}
                        type="button"
                        className="bg-card/50 hover:bg-card/70 transition rounded-lg hud-border px-3 py-3 text-xs tracking-widest uppercase"
                        onClick={async () => {
                          try {
                            const fn = commandMap[label];
                            if (!fn) {
                              console.warn("No command mapped for:", label);
                              return;
                            }
                            await fn();
                            console.log("Command sent:", label);
                          } catch (e: any) {
                            console.error("Command failed:", label, e?.message || e);
                            alert(`Command failed: ${label}\n${e?.message || e}`);
                          }
                        }}
                      >
                        {label}
                      </button>
                    ))}
                  </div>

                  <div className="mt-3 text-[11px] text-muted-foreground">
                    (Placeholder only — commands not wired to Pixhawk yet)
                  </div>
                </div>
              </div>

              {/* FAR-RIGHT PANEL (alert logs) */}
              <div className="flex flex-col">
                <div
                  className="
          hud-border bg-card/30 backdrop-blur-sm rounded-xl overflow-hidden
          h-[80%]
          min-h-[320px]
          p-3
        "
                >
                  <div className="text-xs tracking-widest uppercase text-muted-foreground mb-2">
                    Alert Logs
                  </div>

                  {/* Placeholder list */}
                  <div className="space-y-2 text-sm overflow-auto max-h-full pr-1">
                    {Array.from({ length: 10 }).map((_, i) => (
                      <div
                        key={i}
                        className="rounded-lg bg-background/40 p-2 hud-border"
                      >
                        <div className="flex justify-between text-[11px] text-muted-foreground">
                          <span>2026-02-12 16:2{i}</span>
                          <span className="text-yellow-400">WARNING</span>
                        </div>
                        <div className="mt-1 text-foreground/90">
                          Placeholder alert message #{i + 1}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="text-xs tracking-widest uppercase text-muted-foreground mb-2">
                </div>

                <img
                  src="/capstone-logo.png"
                  alt="Capstone Logo"
                  className="
          absolute bottom-3 right-3
          w-[120px] h-auto
          object-contain
        "
                />
              </div>
            </div>
          </div>
        </div>
      </div>
      <MissionConfigurator
        isOpen={missionOpen}
        onClose={() => setMissionOpen(false)}
        tileUrl={TILE_URL}
        center={currentPosition}
      />

      {/* Footer/status */}
      <div className="pointer-events-none absolute bottom-2 left-1/2 -translate-x-1/2 text-xs text-muted-foreground flex items-center gap-2 bg-card/40 backdrop-blur-sm px-3 py-1 rounded z-20">
      </div>
    </div >
  );
}
export default DroneInterface;
