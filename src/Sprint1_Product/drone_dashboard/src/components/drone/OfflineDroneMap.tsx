import React from "react";
import { Map } from "lucide-react";

interface GpsPing {
  id: string;
  latitude: number;
  longitude: number;
  timestamp: Date;
  altitude?: number;
}

interface DroneMapProps {
  currentPosition: { latitude: number; longitude: number };
  gpsPings: GpsPing[];
  selectedPingId: string | null;
}

// Your bounds (top-left & bottom-right)
const MAP_BOUNDS = {
  // top-left
  maxLat: 43.01469,
  minLng: -81.29022,
  // bottom-right
  minLat: 43.0044,
  maxLng: -81.26297,
};

// Convert lat/lng -> percentage inside the image
function project(lat: number, lng: number) {
  const x =
    ((lng - MAP_BOUNDS.minLng) / (MAP_BOUNDS.maxLng - MAP_BOUNDS.minLng)) * 100;

  const y =
    (1 - (lat - MAP_BOUNDS.minLat) / (MAP_BOUNDS.maxLat - MAP_BOUNDS.minLat)) *
    100;

  return { x, y };
}

const OfflineDroneMap: React.FC<DroneMapProps> = ({
  currentPosition,
  gpsPings,
  selectedPingId,
}) => {
  const dronePos = project(currentPosition.latitude, currentPosition.longitude);

  return (
    <div className="tactical-panel h-full min-h-[300px] flex flex-col">
      <div className="flex items-center justify-between mb-2">
        <div className="flex items-center gap-2">
          <Map className="w-5 h-5 text-primary" />
          <h2 className="font-display text-sm tracking-wider text-primary">
            TACTICAL MAP (OFFLINE OSM)
          </h2>
        </div>
        <div className="flex items-center gap-2 text-xs text-muted-foreground">
          <span className="w-2 h-2 rounded-full bg-primary animate-pulse" />
          LIVE
        </div>
      </div>

      <div className="flex-1 relative rounded overflow-hidden border border-border/30">
        {/* Static OpenStreetMap-based image */}
        <img
          src="/maps/map1.png"
          alt="Offline OSM map"
          className="w-full h-full object-cover"
        />

        {/* Drone marker */}
        <div
          className="absolute"
          style={{
            left: `${dronePos.x}%`,
            top: `${dronePos.y}%`,
            transform: "translate(-50%, -50%)",
          }}
        >
          <div
            style={{
              width: 24,
              height: 24,
              borderRadius: "50%",
              background: "hsl(var(--primary))",
              border: "2px solid hsl(var(--primary-foreground))",
              boxShadow:
                "0 0 20px hsl(var(--primary)), 0 0 40px hsl(var(--primary) / 0.5)",
            }}
          />
        </div>

        {/* GPS pings */}
        {gpsPings.map((ping, index) => {
          const pos = project(ping.latitude, ping.longitude);
          const isSelected = ping.id === selectedPingId;
          const opacity = 1 - index * 0.1;

          return (
            <div
              key={ping.id}
              className="absolute"
              style={{
                left: `${pos.x}%`,
                top: `${pos.y}%`,
                transform: "translate(-50%, -50%)",
              }}
            >
              <div
                style={{
                  width: isSelected ? 16 : 12,
                  height: isSelected ? 16 : 12,
                  borderRadius: "50%",
                  background: isSelected
                    ? "hsl(var(--accent))"
                    : "hsl(var(--secondary))",
                  border: `2px solid ${
                    isSelected
                      ? "hsl(var(--accent))"
                      : "hsl(var(--muted-foreground))"
                  }`,
                  opacity,
                  boxShadow: isSelected
                    ? "0 0 15px hsl(var(--accent))"
                    : "none",
                }}
              />
            </div>
          );
        })}

        {/* HUD border */}
        <div className="absolute inset-0 pointer-events-none border border-primary/20 rounded" />

        {/* Legend */}
        <div className="absolute bottom-2 left-2 bg-background/80 backdrop-blur-sm p-2 rounded text-xs space-y-1 pointer-events-auto">
          <div className="flex items-center gap-2">
            <span className="w-3 h-3 rounded-full bg-primary shadow-[0_0_10px_hsl(var(--primary))]" />
            <span>Drone</span>
          </div>
          <div className="flex items-center gap-2">
            <span className="w-3 h-3 rounded-full bg-accent" />
            <span>Selected Ping</span>
          </div>
          <div className="flex items-center gap-2">
            <span className="w-3 h-3 rounded-full bg-secondary" />
            <span>GPS Pings</span>
          </div>
        </div>
      </div>
    </div>
  );
};

export default OfflineDroneMap;
