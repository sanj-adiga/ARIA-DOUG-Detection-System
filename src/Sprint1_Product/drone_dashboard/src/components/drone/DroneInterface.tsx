import React, { useState, useEffect, useCallback } from "react";
import CameraFeed from "./CameraFeed";
import GpsCompass from "./GpsCompass";
import GpsPingList from "./GpsPingList";
import MessagePanel from "./MessagePanel";
import StatusIndicator from "./StatusIndicator";
import OfflineDroneMap from "./OfflineDroneMap";

import {
  Wifi,
  WifiOff,
  Battery,
  Thermometer,
  Signal,
  Satellite,
  Radio,
} from "lucide-react";

interface GpsPing {
  id: string;
  latitude: number;
  longitude: number;
  timestamp: Date;
  altitude?: number;
}

interface Message {
  id: string;
  text: string;
  timestamp: Date;
  type: "sent" | "received" | "system";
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

const TELEMETRY_URL = "http://10.42.0.1:8000/telemetry";

const DroneInterface: React.FC = () => {
  const [isConnected, setIsConnected] = useState(true);
  const [heading, setHeading] = useState(45);
  const [battery, setBattery] = useState(87);
  const [signalStrength, setSignalStrength] = useState(92);
  const [temperature, setTemperature] = useState(42);
  const [satellites, setSatellites] = useState(12);

  const [currentPosition, setCurrentPosition] = useState({
    latitude: 43.00896,
    longitude: -81.27432,
  });

  const [gpsPings, setGpsPings] = useState<GpsPing[]>([]);
  const [selectedPingId, setSelectedPingId] = useState<string>("");

  const [messages, setMessages] = useState<Message[]>([
    {
      id: "1",
      text: "System initialized",
      timestamp: new Date(Date.now() - 300000),
      type: "system",
    },
    {
      id: "2",
      text: "Connection established",
      timestamp: new Date(Date.now() - 290000),
      type: "system",
    },
    {
      id: "3",
      text: "Beginning surveillance sweep",
      timestamp: new Date(Date.now() - 200000),
      type: "sent",
    },
    {
      id: "4",
      text: "Copy. Monitoring sector 7.",
      timestamp: new Date(Date.now() - 180000),
      type: "received",
    },
  ]);

  useEffect(() => {
    const interval = setInterval(() => {
      setHeading((prev) => (prev + Math.random() * 2 - 1 + 360) % 360);
    }, 1000);
    return () => clearInterval(interval);
  }, []);

  useEffect(() => {
    const interval = setInterval(async () => {
      try {
        const res = await fetch(TELEMETRY_URL);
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

  useEffect(() => {
    const interval = setInterval(() => {
      setBattery((prev) => Math.max(0, prev - Math.random() * 0.1));
      setSignalStrength((prev) =>
        Math.max(0, Math.min(100, prev + (Math.random() - 0.5) * 5))
      );
      setTemperature((prev) =>
        Math.max(20, Math.min(80, prev + (Math.random() - 0.5) * 2))
      );
      setSatellites((prev) =>
        Math.max(4, Math.min(16, prev + Math.floor(Math.random() * 3) - 1))
      );
    }, 3000);
    return () => clearInterval(interval);
  }, []);

  const handleSendMessage = useCallback((text: string) => {
    const newMessage: Message = {
      id: Date.now().toString(),
      text,
      timestamp: new Date(),
      type: "sent",
    };
    setMessages((prev) => [...prev, newMessage]);

    setTimeout(() => {
      const responses = [
        "Message received. Acknowledged.",
        "Copy that. Standing by.",
        "Roger. Continuing operation.",
        "Confirmed. Adjusting course.",
      ];
      const response: Message = {
        id: (Date.now() + 1).toString(),
        text: responses[Math.floor(Math.random() * responses.length)],
        timestamp: new Date(),
        type: "received",
      };
      setMessages((prev) => [...prev, response]);
    }, 1000 + Math.random() * 2000);
  }, []);

  const handleSelectPing = useCallback((ping: GpsPing) => {
    setSelectedPingId(ping.id);
  }, []);

  const selectedPing =
    gpsPings.find((p) => p.id === selectedPingId) || gpsPings[0] || null;

  return (
    <div className="relative h-screen w-screen bg-background overflow-hidden">
      {/* Base layer: camera feed */}
      {/* <CameraFeed isConnected={isConnected} className="absolute inset-0" /> */}
      <CameraFeed className="absolute inset-0" />

      {/* Overlay layer */}
      <div className="absolute inset-0 pointer-events-none">
        {/* Top header/status bar */}
        <div className="pointer-events-auto absolute top-0 left-0 right-0 p-3 sm:p-4">
          <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-3">
            <div className="bg-card/60 backdrop-blur-sm rounded-lg hud-border px-4 py-3">
              <h1 className="font-display text-lg sm:text-2xl text-primary glow-text tracking-wider">
                A.R.I.A and D.O.U.G
              </h1>
              <p className="text-[10px] text-muted-foreground mt-1 tracking-widest uppercase">
                Tactical Monitoring Interface v2.0
              </p>
            </div>

            <div className="flex flex-wrap gap-2">
              <StatusIndicator
                label="Connection"
                value={isConnected ? "ONLINE" : "OFFLINE"}
                status={isConnected ? "good" : "danger"}
                icon={isConnected ? <Wifi className="w-4 h-4" /> : <WifiOff className="w-4 h-4" />}
              />
              <StatusIndicator
                label="Battery"
                value={`${battery.toFixed(0)}%`}
                status={battery > 50 ? "good" : battery > 20 ? "warning" : "danger"}
                icon={<Battery className="w-4 h-4" />}
              />
              <StatusIndicator
                label="Signal"
                value={`${signalStrength.toFixed(0)}%`}
                status={signalStrength > 70 ? "good" : signalStrength > 40 ? "warning" : "danger"}
                icon={<Signal className="w-4 h-4" />}
              />
              <StatusIndicator
                label="Temp"
                value={`${temperature.toFixed(0)}°C`}
                status={temperature < 60 ? "good" : temperature < 75 ? "warning" : "danger"}
                icon={<Thermometer className="w-4 h-4" />}
              />
              <StatusIndicator
                label="GPS"
                value={`${satellites} SAT`}
                status={satellites >= 8 ? "good" : satellites >= 4 ? "warning" : "danger"}
                icon={<Satellite className="w-4 h-4" />}
              />
            </div>
          </div>
        </div>

        {/* Map (bottom-right overlay) */}
        <div className="pointer-events-auto absolute bottom-4 left-4 w-[320px] h-[220px] sm:w-[420px] sm:h-[280px] lg:w-[520px] lg:h-[340px]">
          <div className="h-full w-full">
            <OfflineDroneMap
              currentPosition={currentPosition}
              gpsPings={gpsPings}
              selectedPingId={selectedPingId}
            />
          </div>
        </div>

        {/* Compass (top-right, under header) */}
        <div className="pointer-events-auto absolute top-[96px] sm:top-[104px] right-4 w-[260px]">
          <GpsCompass currentPosition={currentPosition} latestPing={selectedPing} heading={heading} />
        </div>

        {/* GPS Pings (bottom-left) */}
        <div className="pointer-events-auto absolute bottom-4 right-4 w-[320px]">
          <GpsPingList pings={gpsPings} selectedPingId={selectedPingId} onSelectPing={handleSelectPing} />
        </div>

        {/* Messages (right-middle; collapses nicely on smaller screens) */}
        <div className="pointer-events-auto absolute top-[96px] sm:top-[104px] left-4 sm:left-auto sm:right-4 sm:top-auto sm:bottom-[360px] w-[320px] max-w-[calc(100vw-2rem)]">
          <MessagePanel messages={messages} onSendMessage={handleSendMessage} isConnected={isConnected} />
        </div>

        {/* Footer/status (bottom center) */}
        <div className="pointer-events-none absolute bottom-2 left-1/2 -translate-x-1/2 text-xs text-muted-foreground flex items-center gap-2 bg-card/40 backdrop-blur-sm px-3 py-1 rounded">
          <Radio className="w-4 h-4 text-primary animate-pulse" />
          <span>Transmitting on secure channel</span>
        </div>
      </div>
    </div>
  );
};

export default DroneInterface;
