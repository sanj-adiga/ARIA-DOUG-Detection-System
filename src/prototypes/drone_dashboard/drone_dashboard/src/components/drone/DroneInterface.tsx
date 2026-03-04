import React, { useState, useEffect, useCallback, useMemo } from "react";
import CameraFeed from "./CameraFeed";
import CrowdDensitySlideshow from "./CrowdDensitySlideshow";
import OfflineDroneMap from "./OfflineDroneMap";
import MissionConfigurator from "./MissionConfigurator";
import { Button } from "@/components/ui/button";
import { Radio } from "lucide-react";
import { useFallenAlerts } from "@/hooks/useFallenAlerts";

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
    serialOpen?: boolean;
    connected: boolean;
    port?: string | null;
    baud?: number | null;
    lastError: string | null;
    lastHeartbeat: number | null;
    lastHeartbeatAgeSec?: number | null;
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

// Local MAVLink radio bridge
const COMMAND_BASE_URL = "http://localhost:8765";
const TELEMETRY_URL = "http://localhost:8765/telemetry";

// Keep tiles pointed at Pi (offline tiles server)
const TILE_URL = "http://localhost:8765/tiles/{z}/{x}/{y}.png";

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

type FlashState = "ok" | "err" | null;

const DroneInterface: React.FC = () => {
  const [cameraMode, setCameraMode] = useState<"raw" | "boxes">("raw");
  const [manualMarkers, setManualMarkers] = useState<ManualMarker[]>([]);
  const [missionOpen, setMissionOpen] = useState(false);

  const [ports, setPorts] = useState<{ path: string; manufacturer?: string }[]>(
    []
  );
  const [selectedPort, setSelectedPort] = useState<string>("");
  const [baud, setBaud] = useState<number>(57600);

  const [currentPosition, setCurrentPosition] = useState({
    latitude: 43.00896,
    longitude: -81.27432,
  });

  const [gpsPings, setGpsPings] = useState<GpsPing[]>([]);
  const [selectedPingId, setSelectedPingId] = useState<string>("");
  const [telemetry, setTelemetry] = useState<TelemetryResponse | null>(null);

  // NEW: command UI feedback states
  const [commandBusy, setCommandBusy] = useState<Record<string, boolean>>({});
  const [commandFlash, setCommandFlash] = useState<Record<string, FlashState>>(
    {}
  );

  const { alerts: fallenAlerts, clearAlerts } = useFallenAlerts(cameraMode === "boxes");

  // Derived radio state from telemetry
  const radioSerialOpen = telemetry?.link?.serialOpen === true;
  const radioConnected = telemetry?.link?.connected === true;

  const linkText = radioConnected
    ? "CONNECTED"
    : radioSerialOpen
      ? "SERIAL OPEN"
      : "DISCONNECTED";

  const linkClass = radioConnected
    ? "text-green-400 font-semibold"
    : radioSerialOpen
      ? "text-yellow-400 font-semibold"
      : "text-red-400 font-semibold";

  const armed = telemetry?.armed === true;
  const armedText = telemetry?.armed == null ? "—" : armed ? "YES" : "NO";
  const armedClass =
    telemetry?.armed == null
      ? ""
      : armed
        ? "text-green-400 font-semibold"
        : "text-orange-400 font-semibold";

  const lastErr = telemetry?.link?.lastError ?? null;

  const sendCommand = useCallback(async (path: string, body?: any) => {
    const res = await fetch(`${COMMAND_BASE_URL}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: body ? JSON.stringify(body) : undefined,
    });

    const data = await res.json().catch(() => ({}));

    if (!res.ok || data?.ok === false) {
      throw new Error(data?.error || data?.detail || `HTTP ${res.status}`);
    }

    return data;
  }, []);

  // One-shot telemetry fetch (so we can refresh immediately after connect/disconnect)
  const fetchTelemetryOnce = useCallback(async () => {
    const res = await fetch(TELEMETRY_URL, { cache: "no-store" });
    if (!res.ok) throw new Error(`Telemetry HTTP ${res.status}`);
    const data: TelemetryResponse = await res.json();
    setTelemetry(data);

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

    return data;
  }, [selectedPingId]);

  // Radio helpers
  const refreshPorts = useCallback(async () => {
    const res = await fetch(`${COMMAND_BASE_URL}/ports`, { cache: "no-store" });
    if (!res.ok) throw new Error(`Ports HTTP ${res.status}`);
    const data = await res.json();
    setPorts(data);
    if (!selectedPort && data?.length) setSelectedPort(data[0].path);
  }, [selectedPort]);

  const connectRadio = useCallback(async () => {
    if (!selectedPort) throw new Error("No COM port selected");
    await sendCommand("/connect", { path: selectedPort, baud });
    await fetchTelemetryOnce();
  }, [sendCommand, selectedPort, baud, fetchTelemetryOnce]);

  const disconnectRadio = useCallback(async () => {
    await sendCommand("/disconnect");
    await fetchTelemetryOnce().catch(() => setTelemetry(null));
  }, [sendCommand, fetchTelemetryOnce]);

  useEffect(() => {
    refreshPorts().catch(console.error);
  }, [refreshPorts]);

  // Commands to Pixhawk (only include endpoints you implemented)
  const commandMap: Record<string, () => Promise<any>> = {
    ARM: () => sendCommand("/command/arm"),
    DISARM: () => sendCommand("/command/disarm"),

    STABILIZE: () => sendCommand("/command/mode", { mode: "STABILIZE" }),
    GUIDED: () => sendCommand("/command/mode", { mode: "GUIDED" }),
    AUTO: () => sendCommand("/command/mode", { mode: "AUTO" }),
    "SMART RTL": () => sendCommand("/command/mode", { mode: "SMART_RTL" }),
    BRAKE: () => sendCommand("/command/mode", { mode: "BRAKE" }),

    LOITER: () => sendCommand("/command/mode", { mode: "LOITER" }),
    "ALT HOLD": () => sendCommand("/command/mode", { mode: "ALT_HOLD" }),
    RTL: () => sendCommand("/command/mode", { mode: "RTL" }),
    LAND: () => sendCommand("/command/mode", { mode: "LAND" }),
    TAKEOFF: () => sendCommand("/command/takeoff", { alt: 1.0 }),
  };

  const commandButtons = useMemo(
    () => [
      "ARM",
      "DISARM",
      "STABILIZE",
      "ALT HOLD",
      "LOITER",
      "GUIDED",
      "AUTO",
      "SMART RTL",
      "BRAKE",
      "RTL",
      "LAND",
      "TAKEOFF",
    ],
    []
  );

  // Helper: choose button variant by command
  const buttonVariantFor = useCallback(
    (label: string): React.ComponentProps<typeof Button>["variant"] => {
      // Treat DISARM as "destructive-ish" too
      if (label === "DISARM") return "destructive";
      // Return/land/safety-ish -> outline
      if (label === "RTL" || label === "LAND" || label === "SMART RTL")
        return "outline";
      // Arm/takeoff -> default
      if (label === "ARM" || label === "TAKEOFF") return "default";
      // Most mode changes -> secondary
      return "secondary";
    },
    []
  );

  // Helper: run command with UI feedback
  const runCommand = useCallback(
    async (label: string) => {
      const fn = commandMap[label];
      if (!fn) return;

      if (!radioConnected) return;

      setCommandBusy((p) => ({ ...p, [label]: true }));
      setCommandFlash((p) => ({ ...p, [label]: null }));

      try {
        await fn();

        setCommandFlash((p) => ({ ...p, [label]: "ok" }));
        window.setTimeout(() => {
          setCommandFlash((p) => ({ ...p, [label]: null }));
        }, 650);
      } catch (e: any) {
        setCommandFlash((p) => ({ ...p, [label]: "err" }));
        window.setTimeout(() => {
          setCommandFlash((p) => ({ ...p, [label]: null }));
        }, 950);

        console.error("Command failed:", label, e?.message || e);
        alert(`Command failed: ${label}\n${e?.message || e}`);
      } finally {
        setCommandBusy((p) => ({ ...p, [label]: false }));
      }
    },
    [commandMap, radioConnected]
  );

  // -------- Telemetry polling --------
  useEffect(() => {
    let alive = true;
    let controller: AbortController | null = null;

    const tick = async () => {
      try {
        controller?.abort();
        controller = new AbortController();

        const res = await fetch(TELEMETRY_URL, {
          cache: "no-store",
          signal: controller.signal,
        });
        if (!res.ok) throw new Error(`Telemetry HTTP ${res.status}`);

        const data: TelemetryResponse = await res.json();
        if (!alive) return;

        setTelemetry(data);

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
        console.error("Telemetry poll error:", err);
      }
    };

    tick();
    const interval = setInterval(tick, 1000);

    return () => {
      alive = false;
      controller?.abort();
      clearInterval(interval);
    };
  }, [selectedPingId]);

  // -------- Marker actions --------
  const coordText = useCallback(() => {
    const lat = currentPosition.latitude.toFixed(6);
    const lng = currentPosition.longitude.toFixed(6);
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
    return `sms:${SMS_TO_NUMBER}?body=${body}`;
  }, [coordText]);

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
    <div className="flex flex-col h-screen w-screen bg-background overflow-hidden">
      {/* Top header/status bar */}
      <div className="pointer-events-auto shrink-0 p-3 sm:p-4 z-20">
        <div className="flex items-center justify-between gap-3">
          {/* LEFT: title */}
          <div className="bg-card/60 backdrop-blur-sm rounded-lg hud-border px-4 py-3 w-fit shrink-0">
            <h1 className="font-display text-lg sm:text-2xl text-primary glow-text tracking-wider">
              A.R.I.A. and D.O.U.G.
            </h1>
            {/* small status under title */}
            <div className="mt-1 text-[11px] flex gap-2 items-center">
              <span className="text-muted-foreground">Radio:</span>
              <span className={linkClass}>{linkText}</span>
              <span className="text-muted-foreground">
                {telemetry?.link?.port
                  ? `(${telemetry.link.port}${telemetry.link.baud ? ` @ ${telemetry.link.baud}` : ""
                  })`
                  : ""}
              </span>
              {telemetry?.link?.lastHeartbeatAgeSec != null && (
                <span className="text-muted-foreground">
                  hb {telemetry.link.lastHeartbeatAgeSec.toFixed(1)}s
                </span>
              )}
            </div>
          </div>

          {/* RIGHT: buttons */}
          <div className="flex items-center gap-2 flex-wrap">
            <button
              type="button"
              onClick={() => setMissionOpen(true)}
              className="bg-card/60 backdrop-blur-sm rounded-lg hud-border px-4 py-2.5 text-xs sm:text-sm tracking-wider uppercase"
            >
              Configure Mission
            </button>

            <button
              type="button"
              onClick={() => refreshPorts().catch((e) => alert(e.message))}
              className="bg-card/60 backdrop-blur-sm rounded-lg hud-border px-4 py-2.5 text-xs sm:text-sm tracking-wider uppercase"
            >
              Refresh Ports
            </button>

            <select
              className="bg-card/60 backdrop-blur-sm rounded-lg hud-border px-3 py-2.5 text-xs sm:text-sm"
              value={selectedPort}
              onChange={(e) => setSelectedPort(e.target.value)}
              disabled={radioSerialOpen}
              title={radioSerialOpen ? "Disconnect to change port" : "Select COM port"}
            >
              <option value="" disabled>
                Select COM
              </option>
              {ports.map((p) => (
                <option key={p.path} value={p.path}>
                  {p.path}
                  {p.manufacturer ? ` (${p.manufacturer})` : ""}
                </option>
              ))}
            </select>

            <select
              className="bg-card/60 backdrop-blur-sm rounded-lg hud-border px-3 py-2.5 text-xs sm:text-sm"
              value={baud}
              onChange={(e) => setBaud(Number(e.target.value))}
              disabled={radioSerialOpen}
              title={radioSerialOpen ? "Disconnect to change baud" : "Select baud"}
            >
              {[57600, 115200].map((b) => (
                <option key={b} value={b}>
                  {b}
                </option>
              ))}
            </select>

            <button
              type="button"
              onClick={() => connectRadio().catch((e) => alert(e.message))}
              disabled={radioSerialOpen}
              className={`bg-card/60 backdrop-blur-sm rounded-lg hud-border px-4 py-2.5 text-xs sm:text-sm tracking-wider uppercase inline-flex items-center gap-2 ${radioSerialOpen ? "opacity-50 cursor-not-allowed" : ""
                }`}
            >
              <Radio size={16} />
              Connect Radio
            </button>

            <button
              type="button"
              onClick={() => disconnectRadio().catch((e) => alert(e.message))}
              disabled={!radioSerialOpen}
              className={`bg-card/60 backdrop-blur-sm rounded-lg hud-border px-4 py-2.5 text-xs sm:text-sm tracking-wider uppercase ${!radioSerialOpen ? "opacity-50 cursor-not-allowed" : ""
                }`}
            >
              Disconnect
            </button>

            <button
              type="button"
              onClick={dropMarker}
              className="bg-card/60 backdrop-blur-sm rounded-lg hud-border px-4 py-2.5 text-xs sm:text-sm tracking-wider uppercase"
            >
              Drop Marker
            </button>

            <button
              type="button"
              onClick={copyCoords}
              className="bg-card/60 backdrop-blur-sm rounded-lg hud-border px-4 py-2.5 text-xs sm:text-sm tracking-wider uppercase"
            >
              Copy Coords
            </button>

            <a
              href={smsHref}
              className="bg-card/60 backdrop-blur-sm rounded-lg hud-border px-4 py-2.5 text-xs sm:text-sm tracking-wider uppercase inline-flex items-center"
            >
              SMS Coords
            </a>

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

        {/* Error banner */}
        {lastErr && (
          <div className="mt-2 bg-card/60 backdrop-blur-sm rounded-lg hud-border px-4 py-2 text-xs text-red-300">
            <span className="font-semibold">Radio Error:</span> {lastErr}
          </div>
        )}
      </div>

      {/* Main layout */}
      <div className="flex-1 min-h-0 p-3 sm:p-4">
        <div className="h-full w-full flex gap-4">
          {/* LEFT COLUMN */}
          <div className="flex flex-col gap-3 pointer-events-auto">
            <div className="hud-border bg-card/30 backdrop-blur-sm rounded-xl overflow-hidden w-[min(55vw,830px)] h-[min(55vh,480px)] min-w-[380px] min-h-[255px]">
              <CameraFeed className="w-full h-full" mode={cameraMode} />
            </div>

            <div className="flex gap-3">
              <div className="hud-border bg-card/30 backdrop-blur-sm rounded-xl overflow-hidden w-1/2 h-[min(37vh,315px)] min-h-[180px]">
                <OfflineDroneMap
                  currentPosition={currentPosition}
                  gpsPings={combinedPings}
                  manualMarkers={manualMarkers}
                  selectedPingId={selectedPingId}
                />
              </div>

              <div className="hud-border bg-card/30 backdrop-blur-sm rounded-xl overflow-hidden w-1/2 h-[min(37vh,315px)] min-h-[180px] p-3">
                <div className="text-xs tracking-widest uppercase text-muted-foreground mb-2">
                  Telemetry
                </div>

                <div className="space-y-2 text-sm">
                  <Row label="Source" value={telemetry?.source ?? "—"} />
                  <Row label="Link" value={linkText} valueClassName={linkClass} />
                  <Row
                    label="Mode"
                    value={telemetry?.mode ?? "—"}
                    valueClassName="text-yellow-400 font-semibold"
                  />
                  <Row label="Armed" value={armedText} valueClassName={armedClass} />
                  <Row label="Mission Current" value={telemetry?.mission_current ?? "—"} />
                  <Row label="GPS Fix" value={telemetry?.gps?.fix_type ?? "—"} />
                  <Row label="Satellites" value={telemetry?.gps?.satellites ?? "—"} />
                  <Row
                    label="Alt (m)"
                    value={
                      telemetry?.altitude == null ? "—" : telemetry.altitude.toFixed(2)
                    }
                  />
                  <Row
                    label="Roll/Pitch/Yaw"
                    value={
                      telemetry?.attitude?.roll == null
                        ? "—"
                        : `${telemetry.attitude.roll.toFixed(2)} / ${telemetry.attitude.pitch?.toFixed(2) ?? "—"
                        } / ${telemetry.attitude.yaw?.toFixed(2) ?? "—"}`
                    }
                  />
                  <Row
                    label="Battery (V)"
                    value={
                      telemetry?.battery?.voltage == null
                        ? "—"
                        : telemetry.battery.voltage.toFixed(2)
                    }
                  />
                </div>
              </div>
            </div>
          </div>

          {/* RIGHT SIDE */}
          <div className="flex-1 pointer-events-auto">
            <div className="h-full w-full grid grid-cols-2 gap-3">
              <div className="flex flex-col gap-3">
                <div className="hud-border bg-card/30 backdrop-blur-sm rounded-xl overflow-hidden shrink-0 p-3">
                  <div className="text-xs tracking-widest uppercase text-muted-foreground mb-2">
                    Commands
                  </div>

                  <div className="grid grid-cols-2 gap-2">
                    {commandButtons.map((label) => {
                      const busy = commandBusy[label] === true;
                      const flash = commandFlash[label] ?? null;

                      return (
                        <Button
                          key={label}
                          variant={buttonVariantFor(label)}
                          size="sm"
                          disabled={!radioConnected || busy}
                          className={[
                            "w-full tracking-widest uppercase hud-border",
                            "transition-all duration-150 active:scale-[0.98] hover:-translate-y-[1px]",
                            flash === "ok" ? "ring-2 ring-green-400/70" : "",
                            flash === "err" ? "ring-2 ring-red-400/70" : "",
                            !radioConnected ? "opacity-50 cursor-not-allowed" : "",
                          ].join(" ")}
                          onClick={() => runCommand(label)}
                          title={
                            !radioConnected
                              ? "Commands disabled until heartbeat connected"
                              : busy
                                ? "Sending…"
                                : `Send command: ${label}`
                          }
                        >
                          {busy ? "SENDING…" : label}
                        </Button>
                      );
                    })}
                  </div>

                  <div className="mt-3 text-[11px] text-muted-foreground">
                    Commands are enabled only when heartbeat is connected.
                  </div>
                </div>

                <div className="hud-border bg-card/30 backdrop-blur-sm rounded-xl overflow-hidden flex-1 min-h-[280px] p-3">
                  <div className="text-xs tracking-widest uppercase text-muted-foreground mb-2">
                    Crowd Density
                  </div>
                  <div className="h-[calc(100%-1.5rem)]">
                    <CrowdDensitySlideshow />
                  </div>
                </div>
              </div>

              <div className="flex flex-col gap-3">
                <div className="hud-border bg-card/30 backdrop-blur-sm rounded-xl overflow-hidden flex-1 min-h-[320px] p-3 flex flex-col">
                  <div className="flex items-center justify-between mb-2">
                    <div className="flex items-center gap-2">
                      <span className="text-xs tracking-widest uppercase text-muted-foreground">
                        Alert Logs
                      </span>
                      {fallenAlerts.length > 0 && (
                        <span className="bg-red-500 text-white text-[10px] font-bold rounded-full px-1.5 py-0.5 leading-none">
                          {fallenAlerts.length}
                        </span>
                      )}
                    </div>
                    {fallenAlerts.length > 0 && (
                      <button
                        type="button"
                        onClick={clearAlerts}
                        className="text-[10px] tracking-wider uppercase text-muted-foreground hover:text-foreground transition-colors"
                      >
                        Clear
                      </button>
                    )}
                  </div>

                  <div className="space-y-2 text-sm overflow-auto flex-1 pr-1">
                    {fallenAlerts.length > 0 ? (
                      fallenAlerts.map((a) => (
                        <div
                          key={a.id}
                          className="rounded-lg bg-red-900/30 border border-red-500/40 p-2"
                        >
                          <div className="flex justify-between text-[11px] text-muted-foreground">
                            <span>
                              {a.timestamp.toLocaleTimeString()}
                            </span>
                            <span className="text-red-400 font-semibold">CRITICAL</span>
                          </div>
                          <div className="mt-1 text-foreground/90">
                            Person #{a.personId} fallen — conf {(a.confidence * 100).toFixed(0)}%
                          </div>
                        </div>
                      ))
                    ) : (
                      <div className="text-[11px] text-muted-foreground text-center pt-8">
                        {cameraMode === "boxes"
                          ? "Monitoring... No fallen persons detected."
                          : "Enable ML Boxes to activate fall detection."}
                      </div>
                    )}
                  </div>
                </div>

                <img
                  src="/capstone-logo.png"
                  alt="Capstone Logo"
                  className="shrink-0 self-end w-[120px] h-auto object-contain"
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
        defaultAlt={10}
        apiBaseUrl={COMMAND_BASE_URL}
      />
    </div>
  );
};

export default DroneInterface;