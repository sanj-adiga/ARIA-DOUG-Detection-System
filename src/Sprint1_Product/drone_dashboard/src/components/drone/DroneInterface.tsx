import React, { useState, useEffect, useCallback } from "react";
import CameraFeed from "./CameraFeed";
import GpsCompass from "./GpsCompass";
import GpsPingList from "./GpsPingList";
import MessagePanel from "./MessagePanel";
import StatusIndicator from "./StatusIndicator";
// import DroneMap from "./DroneMap";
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

// Shape of the JSON coming from Python /telemetry
interface TelemetryResponse {
  currentPosition: {
    latitude: number;
    longitude: number;
  };
  gpsPings: {
    id: string;
    latitude: number;
    longitude: number;
    timestamp: number | string; // epoch seconds or ISO string
    altitude?: number;
  }[];
}

// URL of your Pi’s telemetry endpoint
const TELEMETRY_URL = "http://10.42.0.1:8000/telemetry";

const DroneInterface: React.FC = () => {
  const [isConnected, setIsConnected] = useState(true);
  const [heading, setHeading] = useState(45);
  const [battery, setBattery] = useState(87);
  const [signalStrength, setSignalStrength] = useState(92);
  const [temperature, setTemperature] = useState(42);
  const [satellites, setSatellites] = useState(12);

  // 👇 make this state *updatable* from telemetry
  const [currentPosition, setCurrentPosition] = useState({
    latitude: 37.7749,
    longitude: -122.4194,
  });

  // 👇 start with empty history; fill from telemetry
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

  // Simulate heading changes (you can also move this to telemetry later)
  useEffect(() => {
    const interval = setInterval(() => {
      setHeading((prev) => (prev + Math.random() * 2 - 1 + 360) % 360);
    }, 1000);
    return () => clearInterval(interval);
  }, []);

  // ❌ REMOVE: simulated new GPS pings
  // useEffect(() => { ... }, [currentPosition]);

  // ✅ NEW: poll Pi for telemetry (currentPosition + gpsPings)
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

        // Update current position from Pi
        setCurrentPosition({
          latitude: data.currentPosition.latitude,
          longitude: data.currentPosition.longitude,
        });

        // Map telemetry pings into GpsPing[]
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

        // If nothing selected, or the selected one no longer exists,
        // select the latest ping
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
    }, 1000); // every 1 second

    return () => clearInterval(interval);
  }, [selectedPingId]);

  // Simulate status changes (battery, signal, temp, satellites).
  // You can later drive these from telemetry too if you want.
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

    // Simulated response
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
    <div className="min-h-screen bg-background grid-bg p-4 lg:p-6">
      {/* Header */}
      <header className="mb-6">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div>
            <h1 className="font-display text-2xl lg:text-3xl text-primary glow-text tracking-wider">
              DRONE CONTROL SYSTEM
            </h1>
            <p className="text-xs text-muted-foreground mt-1 tracking-widest uppercase">
              Tactical Monitoring Interface v2.0
            </p>
          </div>

          {/* Status bar */}
          <div className="flex flex-wrap gap-2 lg:gap-3">
            <StatusIndicator
              label="Connection"
              value={isConnected ? "ONLINE" : "OFFLINE"}
              status={isConnected ? "good" : "danger"}
              icon={
                isConnected ? (
                  <Wifi className="w-4 h-4" />
                ) : (
                  <WifiOff className="w-4 h-4" />
                )
              }
            />
            <StatusIndicator
              label="Battery"
              value={`${battery.toFixed(0)}%`}
              status={
                battery > 50 ? "good" : battery > 20 ? "warning" : "danger"
              }
              icon={<Battery className="w-4 h-4" />}
            />
            <StatusIndicator
              label="Signal"
              value={`${signalStrength.toFixed(0)}%`}
              status={
                signalStrength > 70
                  ? "good"
                  : signalStrength > 40
                  ? "warning"
                  : "danger"
              }
              icon={<Signal className="w-4 h-4" />}
            />
            <StatusIndicator
              label="Temp"
              value={`${temperature.toFixed(0)}°C`}
              status={
                temperature < 60
                  ? "good"
                  : temperature < 75
                  ? "warning"
                  : "danger"
              }
              icon={<Thermometer className="w-4 h-4" />}
            />
            <StatusIndicator
              label="GPS"
              value={`${satellites} SAT`}
              status={
                satellites >= 8
                  ? "good"
                  : satellites >= 4
                  ? "warning"
                  : "danger"
              }
              icon={<Satellite className="w-4 h-4" />}
            />
          </div>
        </div>
      </header>

      {/* Main grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 lg:gap-6">
        {/* Camera feed */}
        <div className="lg:col-span-6">
          <CameraFeed isConnected={isConnected} />
        </div>

        {/* Map */}
        <div className="lg:col-span-6 h-[400px] lg:h-auto">
          <OfflineDroneMap
            currentPosition={currentPosition}
            gpsPings={gpsPings}
            selectedPingId={selectedPingId}
          />
        </div>

        {/* GPS Compass */}
        <div className="lg:col-span-3">
          <GpsCompass
            currentPosition={currentPosition}
            latestPing={selectedPing}
            heading={heading}
          />
        </div>

        {/* GPS Ping List */}
        <div className="lg:col-span-4">
          <GpsPingList
            pings={gpsPings}
            selectedPingId={selectedPingId}
            onSelectPing={handleSelectPing}
          />
        </div>

        {/* Message Panel */}
        <div className="lg:col-span-5">
          <MessagePanel
            messages={messages}
            onSendMessage={handleSendMessage}
            isConnected={isConnected}
          />
        </div>
      </div>

      {/* Footer status */}
      <footer className="mt-6 flex items-center justify-between text-xs text-muted-foreground">
        <div className="flex items-center gap-2">
          <Radio className="w-4 h-4 text-primary animate-pulse" />
          <span>Transmitting on secure channel</span>
        </div>
        <div>
          System Time:{" "}
          {new Date().toLocaleTimeString("en-US", { hour12: false })}
        </div>
      </footer>
    </div>
  );
};

export default DroneInterface;
