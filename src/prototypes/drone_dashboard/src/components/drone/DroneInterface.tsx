import React, { useState, useEffect, useCallback, useMemo, useRef } from "react";
import CameraFeed from "./CameraFeed";
import CrowdDensitySlideshow from "./CrowdDensitySlideshow";
import OfflineDroneMap from "./OfflineDroneMap";
import MissionConfigurator from "./MissionConfigurator";
import QRCodeModal, { Contact } from "./QRCodeModal";
import { Button } from "@/components/ui/button";
import { Radio, QrCode, UserPlus, X } from "lucide-react";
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

type SystemMessage = {
  id: string;
  text: string;
  type: "info" | "success" | "error" | "warn";
  timestamp: Date;
};

const COMMAND_BASE_URL = "http://localhost:8765";
const TELEMETRY_URL = "http://localhost:8765/telemetry";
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

const SYS_MSG_COLORS: Record<SystemMessage["type"], string> = {
  info:    "text-blue-300",
  success: "text-green-400",
  error:   "text-red-400",
  warn:    "text-yellow-400",
};

const DroneInterface: React.FC = () => {
  const [cameraMode, setCameraMode] = useState<"raw" | "boxes">("raw");
  const [manualMarkers, setManualMarkers] = useState<ManualMarker[]>([]);
  const [missionOpen, setMissionOpen] = useState(false);

  // -------- Auto-LOITER toggle --------
  const [autoLoiterEnabled, setAutoLoiterEnabled] = useState(true);
  const autoLoiterEnabledRef = useRef(true);
  useEffect(() => { autoLoiterEnabledRef.current = autoLoiterEnabled; }, [autoLoiterEnabled]);

  // -------- System Messages --------
  const [systemMessages, setSystemMessages] = useState<SystemMessage[]>([]);

  const pushSystemMsg = useCallback(
    (text: string, type: SystemMessage["type"] = "info") => {
      const msg: SystemMessage = {
        id: `msg-${Date.now()}-${Math.random().toString(16).slice(2)}`,
        text,
        type,
        timestamp: new Date(),
      };
      setSystemMessages((prev) => [msg, ...prev.slice(0, 49)]);
    },
    []
  );

  // -------- Shared Contact Book --------
  const [contacts, setContacts] = useState<Contact[]>([]);
  const [addContactOpen, setAddContactOpen] = useState(false);
  const [newContactName, setNewContactName] = useState('');
  const [newContactNumber, setNewContactNumber] = useState('');

  const handleAddContact = useCallback((contact: Contact) => {
    setContacts((prev) => [...prev, contact]);
  }, []);

  const handleRemoveContact = useCallback((id: string) => {
    setContacts((prev) => prev.filter((c) => c.id !== id));
  }, []);

  const handleSaveNewContact = useCallback(() => {
    const cleaned = newContactNumber.replace(/(?!^\+)\D/g, '');
    if (!cleaned) return;
    const label = newContactName.trim() || cleaned;
    setContacts((prev) => [
      ...prev,
      {
        id: `c-${Date.now()}-${Math.random().toString(16).slice(2)}`,
        label,
        number: cleaned,
      },
    ]);
    setNewContactName('');
    setNewContactNumber('');
    setAddContactOpen(false);
  }, [newContactName, newContactNumber]);

  const [ports, setPorts] = useState<{ path: string; manufacturer?: string }[]>([]);
  const [selectedPort, setSelectedPort] = useState<string>("");
  const [baud, setBaud] = useState<number>(57600);

  const [currentPosition, setCurrentPosition] = useState({
    latitude: 43.00896,
    longitude: -81.27432,
  });

  const [gpsPings, setGpsPings] = useState<GpsPing[]>([]);
  const [selectedPingId, setSelectedPingId] = useState<string>("");
  const [telemetry, setTelemetry] = useState<TelemetryResponse | null>(null);

  const [commandBusy, setCommandBusy] = useState<Record<string, boolean>>({});
  const [commandFlash, setCommandFlash] = useState<Record<string, FlashState>>({});

  const [qrModalOpen, setQrModalOpen] = useState(false);
  const [selectedAlertForQr, setSelectedAlertForQr] = useState<{
    latitude: number;
    longitude: number;
    alertMessage?: string;
  } | null>(null);

  const { alerts: fallenAlerts, clearAlerts, toggleAlert } = useFallenAlerts(cameraMode === "boxes", currentPosition);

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
    if (mappedPings.length > 0 && !mappedPings.find((p) => p.id === selectedPingId)) {
      setSelectedPingId(mappedPings[mappedPings.length - 1].id);
    }
    return data;
  }, [selectedPingId]);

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
      "ARM", "DISARM", "STABILIZE", "ALT HOLD", "LOITER", "GUIDED",
      "AUTO", "SMART RTL", "BRAKE", "RTL", "LAND", "TAKEOFF",
    ],
    []
  );

  const buttonVariantFor = useCallback(
    (label: string): React.ComponentProps<typeof Button>["variant"] => {
      if (label === "DISARM") return "destructive";
      if (label === "RTL" || label === "LAND" || label === "SMART RTL") return "outline";
      if (label === "ARM" || label === "TAKEOFF") return "default";
      return "secondary";
    },
    []
  );

  const runCommand = useCallback(
    async (label: string) => {
      const fn = commandMap[label];
      if (!fn || !radioConnected) return;

      setCommandBusy((p) => ({ ...p, [label]: true }));
      setCommandFlash((p) => ({ ...p, [label]: null }));

      try {
        await fn();
        setCommandFlash((p) => ({ ...p, [label]: "ok" }));
        window.setTimeout(() => setCommandFlash((p) => ({ ...p, [label]: null })), 650);
      } catch (e: any) {
        setCommandFlash((p) => ({ ...p, [label]: "err" }));
        window.setTimeout(() => setCommandFlash((p) => ({ ...p, [label]: null })), 950);
        console.error("Command failed:", label, e?.message || e);
        alert(`Command failed: ${label}\n${e?.message || e}`);
      } finally {
        setCommandBusy((p) => ({ ...p, [label]: false }));
      }
    },
    [commandMap, radioConnected]
  );

  useEffect(() => {
    let alive = true;
    let controller: AbortController | null = null;

    const tick = async () => {
      try {
        controller?.abort();
        controller = new AbortController();
        const res = await fetch(TELEMETRY_URL, { cache: "no-store", signal: controller.signal });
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
        if (mappedPings.length > 0 && !mappedPings.find((p) => p.id === selectedPingId)) {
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

  const activeAlertCount = useMemo(
    () => fallenAlerts.filter((a) => !a.dismissed).length,
    [fallenAlerts]
  );

  // -------- Auto-LOITER on fallen person detection --------
  // Keep a ref so the sendCommand/pushSystemMsg/radioConnected snapshot values
  // are always current when the effect fires, without them being in the dep array
  // (which would cause false re-triggers on every telemetry poll).
  const loiterSentRef = useRef(false);
  const radioConnectedRef = useRef(radioConnected);
  const sendCommandRef = useRef(sendCommand);
  const pushSystemMsgRef = useRef(pushSystemMsg);

  useEffect(() => { radioConnectedRef.current = radioConnected; }, [radioConnected]);
  useEffect(() => { sendCommandRef.current = sendCommand; }, [sendCommand]);
  useEffect(() => { pushSystemMsgRef.current = pushSystemMsg; }, [pushSystemMsg]);

  useEffect(() => {
    const hasActive = activeAlertCount > 0;

    if (hasActive && !loiterSentRef.current) {
      loiterSentRef.current = true;

      if (!autoLoiterEnabledRef.current) {
        // Feature disabled — log detection but do not send command
        pushSystemMsgRef.current(
          "⚠ FALLEN PERSON DETECTED — Auto-LOITER is DISABLED. No command sent.",
          "warn"
        );
        return;
      }

      if (radioConnectedRef.current) {
        pushSystemMsgRef.current(
          "⚠ FALLEN PERSON DETECTED — Sending LOITER to DOUG…",
          "warn"
        );
        sendCommandRef.current("/command/mode", { mode: "LOITER" })
          .then(() => {
            pushSystemMsgRef.current(
              "✔ LOITER confirmed. DOUG is holding position until alert dismissed by ground station.",
              "success"
            );
          })
          .catch((err: any) => {
            pushSystemMsgRef.current(
              `✖ LOITER FAILED: ${err?.message ?? String(err)} — Manual intervention required!`,
              "error"
            );
          });
      } else {
        // Radio not connected — log the intent so operators are still aware
        pushSystemMsgRef.current(
          "⚠ FALLEN PERSON DETECTED — Radio disconnected. LOITER will be sent once connected.",
          "warn"
        );
        pushSystemMsgRef.current(
          "⚠ DOUG should be in LOITER until this alert is dismissed by ground station.",
          "warn"
        );
      }
    } else if (!hasActive && loiterSentRef.current) {
      loiterSentRef.current = false;
      pushSystemMsgRef.current(
        "✔ All alerts dismissed — DOUG may resume normal operations.",
        "info"
      );
    }
  }, [activeAlertCount]); // ONLY re-run when alert count changes — not on every telemetry tick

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
      {/* Top header */}
      <div className="pointer-events-auto shrink-0 p-1.5 sm:p-2 z-20">
        <div className="flex items-center justify-start gap-3">
          <img
            src="/red_hot_compile_peppers_teal_logo.png"
            alt="Red Hot Compile Peppers Logo"
            className="w-20 h-20 object-contain"
          />
          <div className="bg-card/60 backdrop-blur-sm rounded-lg hud-border px-5 py-2.5 w-fit shrink-0">
            <h1 className="font-display text-2xl sm:text-3xl text-primary glow-text tracking-wider">
              A.R.I.A. and D.O.U.G.
            </h1>
            <div className="mt-0.5 text-[10px] flex gap-2 items-center">
              <span className="text-muted-foreground">Radio:</span>
              <span className={linkClass}>{linkText}</span>
              <span className="text-muted-foreground">
                {telemetry?.link?.port
                  ? `(${telemetry.link.port}${telemetry.link.baud ? ` @ ${telemetry.link.baud}` : ""})`
                  : ""}
              </span>
              {telemetry?.link?.lastHeartbeatAgeSec != null && (
                <span className="text-muted-foreground">
                  hb {telemetry.link.lastHeartbeatAgeSec.toFixed(1)}s
                </span>
              )}
            </div>
          </div>
        </div>
        {lastErr && (
          <div className="mt-1 bg-card/60 backdrop-blur-sm rounded-lg hud-border px-4 py-2 text-xs text-red-300">
            <span className="font-semibold">Radio Error:</span> {lastErr}
          </div>
        )}
      </div>

      {/* Main layout */}
      <div className="flex-1 min-h-0 p-2 sm:p-3">
        <div className="h-full w-full flex gap-3">
          {/* LEFT COLUMN */}
          <div className="flex flex-col gap-2 pointer-events-auto relative">
            <div className="hud-border bg-card/30 backdrop-blur-sm rounded-xl overflow-hidden w-[min(55vw,830px)] h-[min(55vh,480px)] min-w-[380px] min-h-[255px] relative">
              <CameraFeed className="w-full h-full" mode={cameraMode} />
              <button
                type="button"
                onClick={() => setCameraMode((m) => (m === "raw" ? "boxes" : "raw"))}
                className="absolute top-2 right-2 bg-card/80 backdrop-blur-sm rounded-lg hud-border px-3 py-1.5 flex items-center gap-2 select-none z-10 hover:bg-card transition-colors"
                aria-pressed={cameraMode === "boxes"}
                title="Toggle ML Boxes"
              >
                <span className="text-xs tracking-wide uppercase text-foreground/90">ML</span>
                <span className={[
                  "relative inline-flex h-6 w-11 items-center rounded-full transition-colors",
                  cameraMode === "boxes" ? "bg-primary/80" : "bg-muted/60",
                ].join(" ")}>
                  <span className={[
                    "inline-block h-5 w-5 transform rounded-full bg-white shadow transition-transform",
                    cameraMode === "boxes" ? "translate-x-6" : "translate-x-0.5",
                  ].join(" ")} />
                </span>
              </button>
            </div>

            <div className="flex gap-2">
              <div className="hud-border bg-card/30 backdrop-blur-sm rounded-xl overflow-hidden w-1/2 h-[min(37vh,315px)] min-h-[180px]">
                <OfflineDroneMap
                  currentPosition={currentPosition}
                  gpsPings={combinedPings}
                  manualMarkers={manualMarkers}
                  selectedPingId={selectedPingId}
                />
              </div>

              <div className="hud-border bg-card/30 backdrop-blur-sm rounded-xl overflow-hidden w-1/2 h-[min(37vh,315px)] min-h-[180px] p-2 flex flex-col">
                <div className="text-xs tracking-widest uppercase text-muted-foreground mb-1">
                  Telemetry & Radio
                </div>
                <div className="space-y-1 text-[10px] mb-2 pb-2 border-b border-muted/30">
                  <div className="flex gap-1">
                    <button
                      type="button"
                      onClick={() => refreshPorts().catch((e) => alert(e.message))}
                      className="bg-card/60 backdrop-blur-sm rounded px-2 py-1 hud-border text-[9px] tracking-wide uppercase flex-1"
                    >
                      Refresh
                    </button>
                    <select
                      className="bg-card/60 backdrop-blur-sm rounded px-1.5 py-1 hud-border text-[9px] flex-1"
                      value={selectedPort}
                      onChange={(e) => setSelectedPort(e.target.value)}
                      disabled={radioSerialOpen}
                    >
                      <option value="" disabled>Port</option>
                      {ports.map((p) => (
                        <option key={p.path} value={p.path}>{p.path}</option>
                      ))}
                    </select>
                    <select
                      className="bg-card/60 backdrop-blur-sm rounded px-1.5 py-1 hud-border text-[9px] flex-1"
                      value={baud}
                      onChange={(e) => setBaud(Number(e.target.value))}
                      disabled={radioSerialOpen}
                    >
                      {[57600, 115200].map((b) => (
                        <option key={b} value={b}>{b}</option>
                      ))}
                    </select>
                  </div>
                  <div className="flex gap-1">
                    <button
                      type="button"
                      onClick={() => connectRadio().catch((e) => alert(e.message))}
                      disabled={radioSerialOpen}
                      className={`bg-card/60 backdrop-blur-sm rounded px-2 py-1 hud-border text-[9px] tracking-wide uppercase flex-1 inline-flex items-center justify-center gap-1 ${radioSerialOpen ? "opacity-50 cursor-not-allowed" : ""}`}
                    >
                      <Radio size={10} />
                      Conn
                    </button>
                    <button
                      type="button"
                      onClick={() => disconnectRadio().catch((e) => alert(e.message))}
                      disabled={!radioSerialOpen}
                      className={`bg-card/60 backdrop-blur-sm rounded px-2 py-1 hud-border text-[9px] tracking-wide uppercase flex-1 ${!radioSerialOpen ? "opacity-50 cursor-not-allowed" : ""}`}
                    >
                      Disc
                    </button>
                  </div>
                </div>
                <div className="space-y-1 text-[11px] overflow-y-auto flex-1">
                  <Row label="Source" value={telemetry?.source ?? "—"} />
                  <Row label="Link" value={linkText} valueClassName={linkClass} />
                  <Row label="Mode" value={telemetry?.mode ?? "—"} valueClassName="text-yellow-400 font-semibold" />
                  <Row label="Armed" value={armedText} valueClassName={armedClass} />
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

          {/* RIGHT SIDE */}
          <div className="flex-1 pointer-events-auto">
            <div className="h-full w-full grid grid-cols-2 gap-2">

              {/* LEFT sub-column */}
              <div className="flex flex-col gap-2">
                <Button
                  onClick={() => setMissionOpen(true)}
                  variant="default"
                  size="lg"
                  className="w-full tracking-widest uppercase hud-border text-sm font-semibold shrink-0"
                >
                  Configure Mission
                </Button>

                <div className="hud-border bg-card/30 backdrop-blur-sm rounded-xl overflow-hidden shrink-0 p-2">
                  <div className="text-xs tracking-widest uppercase text-muted-foreground mb-1">
                    Commands
                  </div>
                  <div className="grid grid-cols-2 gap-1">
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
                            "w-full tracking-widest uppercase hud-border text-xs",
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
                  <div className="mt-2 text-[10px] text-muted-foreground">
                    Commands are enabled only when heartbeat is connected.
                  </div>
                </div>

                {/* Crowd Density — now expands to fill remaining space */}
                <div className="hud-border bg-card/30 backdrop-blur-sm rounded-xl overflow-hidden flex-1 p-2">
                  <div className="text-xs tracking-widest uppercase text-muted-foreground mb-1">
                    Crowd Density
                  </div>
                  <div className="h-[calc(100%-1.5rem)]">
                    <CrowdDensitySlideshow />
                  </div>
                </div>
              </div>

              {/* RIGHT sub-column: Add Contact + Alert Logs */}
              <div className="flex flex-col gap-2">

                <button
                  type="button"
                  onClick={() => setAddContactOpen((v) => !v)}
                  className="w-full bg-card/50 hover:bg-card/70 transition rounded-lg hud-border px-3 py-2 text-xs tracking-widest uppercase flex items-center justify-center gap-2 shrink-0"
                >
                  <UserPlus size={14} />
                  {addContactOpen ? "Cancel" : "Add Contact"}
                </button>

                {addContactOpen && (
                  <div className="hud-border bg-card/30 backdrop-blur-sm rounded-xl p-3 flex flex-col gap-2 shrink-0">
                    <div className="text-xs tracking-widest uppercase text-muted-foreground">New Contact</div>
                    <div className="flex gap-2">
                      <input
                        type="text"
                        placeholder="Name (optional)"
                        value={newContactName}
                        onChange={(e) => setNewContactName(e.target.value)}
                        className="flex-1 min-w-0 px-2 py-1.5 text-sm rounded border border-primary/20 bg-secondary/30 text-foreground placeholder:text-muted-foreground focus:outline-none focus:ring-1 focus:ring-primary"
                      />
                      <input
                        type="tel"
                        placeholder="+1 555 123 4567"
                        value={newContactNumber}
                        onChange={(e) => setNewContactNumber(e.target.value)}
                        onKeyDown={(e) => e.key === 'Enter' && handleSaveNewContact()}
                        className="flex-1 min-w-0 px-2 py-1.5 text-sm rounded border border-primary/20 bg-secondary/30 text-foreground placeholder:text-muted-foreground focus:outline-none focus:ring-1 focus:ring-primary"
                      />
                      <button
                        type="button"
                        onClick={handleSaveNewContact}
                        disabled={!newContactNumber.trim()}
                        className="bg-primary/80 hover:bg-primary transition rounded px-3 py-1.5 text-xs tracking-wide uppercase text-primary-foreground disabled:opacity-50"
                      >
                        Save
                      </button>
                    </div>
                    {contacts.length > 0 && (
                      <div className="space-y-1 max-h-[100px] overflow-y-auto mt-1">
                        {contacts.map((c) => (
                          <div key={c.id} className="flex items-center justify-between px-2 py-1 rounded border border-primary/20 bg-secondary/30 text-xs">
                            <span className="font-medium text-foreground">{c.label}</span>
                            <div className="flex items-center gap-2">
                              <span className="text-muted-foreground font-mono">{c.number}</span>
                              <button
                                type="button"
                                onClick={() => handleRemoveContact(c.id)}
                                className="text-muted-foreground hover:text-destructive transition-colors"
                              >
                                <X size={12} />
                              </button>
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {/* Alert Logs */}
                <div className="hud-border bg-card/30 backdrop-blur-sm rounded-xl overflow-hidden shrink-0 p-2 flex flex-col max-h-[55vh]">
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
                          className={`rounded-lg p-2 transition-colors ${
                            a.dismissed
                              ? "bg-slate-900/20 border border-slate-500/25"
                              : "bg-red-900/30 border border-red-500/40"
                          }`}
                        >
                          <div className="flex justify-between items-start text-[11px] text-muted-foreground mb-1">
                            <span>{a.timestamp.toLocaleTimeString()}</span>
                            <div className="flex items-center gap-2">
                              <span className={`font-semibold ${a.dismissed ? "text-slate-400" : "text-red-400"}`}>
                                {a.dismissed ? "DISMISSED" : "CRITICAL"}
                              </span>
                              {a.latitude !== undefined && a.longitude !== undefined && (
                                <button
                                  onClick={() => {
                                    setSelectedAlertForQr({
                                      latitude: a.latitude!,
                                      longitude: a.longitude!,
                                      alertMessage: `CRITICAL: Person #${a.personId} fallen - confidence ${(a.confidence * 100).toFixed(0)}%`,
                                    });
                                    setQrModalOpen(true);
                                  }}
                                  className={`p-1 rounded transition-colors ${a.dismissed ? "hover:bg-slate-500/20" : "hover:bg-red-500/20"}`}
                                  title="Share location via QR code"
                                >
                                  <QrCode className={`w-3 h-3 ${a.dismissed ? "text-slate-400" : "text-red-400"}`} />
                                </button>
                              )}
                            </div>
                          </div>
                          <div className="flex justify-between items-center">
                            <div className={a.dismissed ? "text-slate-400/70" : "text-foreground/90"}>
                              Person #{a.personId} fallen — conf {(a.confidence * 100).toFixed(0)}%
                            </div>
                            <button
                              onClick={() => toggleAlert(a.id)}
                              className={`text-[10px] tracking-wide uppercase px-2 py-1 rounded transition-colors ${
                                a.dismissed
                                  ? "bg-slate-500/20 hover:bg-slate-500/40 text-slate-300 hover:text-slate-200"
                                  : "bg-red-500/20 hover:bg-red-500/40 text-red-300 hover:text-red-200"
                              }`}
                            >
                              {a.dismissed ? "Re-activate" : "Dismiss"}
                            </button>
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

                {/* System Log — below Alert Logs, scrollable */}
                <div className="hud-border bg-card/30 backdrop-blur-sm rounded-xl overflow-hidden shrink-0 p-2">
                  <div className="flex items-center justify-between mb-1">
                    <span className="text-xs tracking-widest uppercase text-muted-foreground">
                      System Log
                    </span>
                    <div className="flex items-center gap-2">
                      {/* Auto-LOITER toggle */}
                      <button
                        type="button"
                        onClick={() => {
                          const next = !autoLoiterEnabled;
                          setAutoLoiterEnabled(next);
                          pushSystemMsg(
                            next
                              ? "✔ Auto-LOITER ENABLED — will issue LOITER on fall detection."
                              : "⚠ Auto-LOITER DISABLED — falls will be logged but no LOITER sent.",
                            next ? "success" : "warn"
                          );
                        }}
                        className="flex items-center gap-1.5 select-none"
                        title={autoLoiterEnabled ? "Disable auto-LOITER" : "Enable auto-LOITER"}
                      >
                        <span className={`text-[9px] tracking-widest uppercase font-semibold ${autoLoiterEnabled ? "text-green-400" : "text-yellow-500"}`}>
                          {autoLoiterEnabled ? "AUTO-LOITER ON" : "AUTO-LOITER OFF"}
                        </span>
                        <span className={[
                          "relative inline-flex h-4 w-8 items-center rounded-full transition-colors",
                          autoLoiterEnabled ? "bg-green-500/70" : "bg-yellow-600/50",
                        ].join(" ")}>
                          <span className={[
                            "inline-block h-3 w-3 transform rounded-full bg-white shadow transition-transform",
                            autoLoiterEnabled ? "translate-x-4" : "translate-x-0.5",
                          ].join(" ")} />
                        </span>
                      </button>
                      {systemMessages.length > 0 && (
                        <button
                          type="button"
                          onClick={() => setSystemMessages([])}
                          className="text-[10px] tracking-wider uppercase text-muted-foreground hover:text-foreground transition-colors"
                        >
                          Clear
                        </button>
                      )}
                    </div>
                  </div>
                  <div className="space-y-1 max-h-[110px] overflow-y-auto">
                    {systemMessages.length === 0 ? (
                      <div className="text-[10px] text-muted-foreground/60 italic">
                        No system events yet.
                      </div>
                    ) : (
                      systemMessages.map((msg) => (
                        <div key={msg.id} className="flex gap-2 items-start text-[10px]">
                          <span className="text-muted-foreground/60 shrink-0 font-mono">
                            {msg.timestamp.toLocaleTimeString()}
                          </span>
                          <span className={SYS_MSG_COLORS[msg.type]}>
                            {msg.text}
                          </span>
                        </div>
                      ))
                    )}
                  </div>
                </div>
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

      {selectedAlertForQr && (
        <QRCodeModal
          isOpen={qrModalOpen}
          onClose={() => setQrModalOpen(false)}
          latitude={selectedAlertForQr.latitude}
          longitude={selectedAlertForQr.longitude}
          alertMessage={selectedAlertForQr.alertMessage}
          contacts={contacts}
          onAddContact={handleAddContact}
          onRemoveContact={handleRemoveContact}
        />
      )}
    </div>
  );
};

export default DroneInterface;
