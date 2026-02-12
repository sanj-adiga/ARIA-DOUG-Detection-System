import React, { useState, useEffect, useCallback, useMemo } from "react";
import CameraFeed from "./CameraFeed";
import OfflineDroneMap from "./OfflineDroneMap";

import { Radio } from "lucide-react";

interface GpsPing {
  id: string;
  latitude: number;
  longitude: number;
  timestamp: Date;
  altitude?: number;
}

interface TelemetryResponse {
  currentPosition: { latitude: number; longitude: number };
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

const TELEMETRY_URL = "http://10.42.0.1:8000/telemetry";

const SMS_TO_NUMBER = "TBA";

const DroneInterface: React.FC = () => {
  const [isConnected, setIsConnected] = useState(true);
  const [cameraMode, setCameraMode] = useState<"raw" | "boxes">("raw");
  const [manualMarkers, setManualMarkers] = useState<ManualMarker[]>([]);

  const [currentPosition, setCurrentPosition] = useState({
    latitude: 43.00896,
    longitude: -81.27432,
  });

  const [gpsPings, setGpsPings] = useState<GpsPing[]>([]);
  const [selectedPingId, setSelectedPingId] = useState<string>("");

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
        setIsConnected(true);

        setCurrentPosition({
          latitude: data.currentPosition.latitude,
          longitude: data.currentPosition.longitude,
        });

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
      {/* Base layer: camera feed */}
      <CameraFeed className="absolute inset-0" mode={cameraMode} />

      {/* Overlay layer */}
      <div className="absolute inset-0 pointer-events-none">
        {/* Top header/status bar */}
        <div className="pointer-events-auto absolute top-0 left-0 right-0 p-3 sm:p-4">
          <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-3">
            <div className="bg-card/60 backdrop-blur-sm rounded-lg hud-border px-4 py-3">
              <h1 className="font-display text-lg sm:text-2xl text-primary glow-text tracking-wider">
                A.R.I.A. and D.O.U.G.
              </h1>
              <p className="text-[10px] text-muted-foreground mt-1 tracking-widest uppercase">
                Tactical Monitoring Interface v2.0
              </p>
              <p className="text-[10px] text-muted-foreground mt-1 tracking-widest uppercase">
                Telemetry: {isConnected ? "ONLINE" : "OFFLINE"}
              </p>
            </div>

            <div className="flex flex-wrap gap-2">
              {/* Drop marker */}
              <button
                type="button"
                onClick={dropMarker}
                className="bg-card/60 backdrop-blur-sm rounded-lg hud-border px-4 py-2.5 text-xs sm:text-sm tracking-wider uppercase"
              >
                Drop Marker
              </button>

              {/* Copy coords */}
              <button
                type="button"
                onClick={copyCoords}
                className="bg-card/60 backdrop-blur-sm rounded-lg hud-border px-4 py-2.5 text-xs sm:text-sm tracking-wider uppercase"
              >
                Copy Coords
              </button>

              {/* SMS deep link (best on phone browser) */}
              <a
                href={smsHref}
                className="bg-card/60 backdrop-blur-sm rounded-lg hud-border px-4 py-2.5 text-xs sm:text-sm tracking-wider uppercase inline-flex items-center"
              >
                SMS Coords
              </a>

              {/* Toggle: ML Boxes */}
              <button
                type="button"
                onClick={() =>
                  setCameraMode((m) => (m === "raw" ? "boxes" : "raw"))
                }
                className="bg-card/60 backdrop-blur-sm rounded-lg hud-border px-4 py-2.5 flex items-center gap-3 select-none"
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

        {/* Map (bottom-left overlay) */}
        <div className="pointer-events-auto absolute bottom-4 left-4 w-[320px] h-[220px] sm:w-[420px] sm:h-[280px] lg:w-[520px] lg:h-[340px]">
          <div className="h-full w-full">
            <OfflineDroneMap
              currentPosition={currentPosition}
              gpsPings={combinedPings}
              manualMarkers={manualMarkers}
              selectedPingId={selectedPingId}
            />
          </div>
        </div>

        {/* Footer/status */}
        <div className="pointer-events-none absolute bottom-2 left-1/2 -translate-x-1/2 text-xs text-muted-foreground flex items-center gap-2 bg-card/40 backdrop-blur-sm px-3 py-1 rounded">
          <Radio className="w-4 h-4 text-primary animate-pulse" />
          <span>Transmitting on secure channel</span>
        </div>
      </div>
    </div>
  );
};

export default DroneInterface;
