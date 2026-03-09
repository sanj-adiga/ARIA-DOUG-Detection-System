import React, { useEffect, useState } from "react";
import DroneMap from "./DroneMap";

interface GpsPing {
  id: string;
  latitude: number;
  longitude: number;
  timestamp: Date;
  altitude?: number;
}

interface TelemetryResponse {
  currentPosition: {
    latitude: number;
    longitude: number;
  };
  gpsPings: {
    id: string;
    latitude: number;
    longitude: number;
    timestamp: number | string;
    altitude?: number;
  }[];
}

const TELEMETRY_URL = "http://localhost:8765/telemetry";

const DroneMapContainer: React.FC = () => {
  const [currentPosition, setCurrentPosition] = useState({
    latitude: 43.0,
    longitude: -79.0,
  });

  const [gpsPings, setGpsPings] = useState<GpsPing[]>([]);
  const [selectedPingId, setSelectedPingId] = useState<string | null>(null);

  useEffect(() => {
    const interval = setInterval(async () => {
      try {
        const res = await fetch(TELEMETRY_URL);
        if (!res.ok) return;

        const data: TelemetryResponse = await res.json();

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

        // Optional: auto-select most recent ping
        if (!selectedPingId && mappedPings.length > 0) {
          setSelectedPingId(mappedPings[mappedPings.length - 1].id);
        }
      } catch (err) {
        console.error("Error fetching telemetry:", err);
      }
    }, 1000); // every 1s

    return () => clearInterval(interval);
  }, [selectedPingId]);

  return (
    <DroneMap
      currentPosition={currentPosition}
      gpsPings={gpsPings}
      selectedPingId={selectedPingId}
    />
  );
};

export default DroneMapContainer;
