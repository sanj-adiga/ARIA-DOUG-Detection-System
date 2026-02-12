import React, { useEffect, useRef, useState } from "react";
import mapboxgl from "mapbox-gl";
import "mapbox-gl/dist/mapbox-gl.css";
import { Map, Key } from "lucide-react";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";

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

const DroneMap: React.FC<DroneMapProps> = ({
  currentPosition,
  gpsPings,
  selectedPingId,
}) => {
  const mapContainer = useRef<HTMLDivElement>(null);
  const map = useRef<mapboxgl.Map | null>(null);
  const droneMarker = useRef<mapboxgl.Marker | null>(null);
  const pingMarkers = useRef<mapboxgl.Marker[]>([]);

  const [mapboxToken, setMapboxToken] = useState(
    () => localStorage.getItem("mapbox_token") || ""
  );
  const [tokenInput, setTokenInput] = useState("");
  const [isMapReady, setIsMapReady] = useState(!!mapboxToken);

  const handleSetToken = () => {
    if (tokenInput.trim()) {
      localStorage.setItem("mapbox_token", tokenInput.trim());
      setMapboxToken(tokenInput.trim());
      setIsMapReady(true);
    }
  };

  useEffect(() => {
    if (!mapContainer.current || !mapboxToken) return;

    mapboxgl.accessToken = mapboxToken;

    try {
      map.current = new mapboxgl.Map({
        container: mapContainer.current,
        style: "mapbox://styles/mapbox/dark-v11",
        center: [currentPosition.longitude, currentPosition.latitude],
        zoom: 14,
        pitch: 45,
      });

      map.current.addControl(
        new mapboxgl.NavigationControl({ visualizePitch: true }),
        "top-right"
      );

      // Create drone marker
      const droneEl = document.createElement("div");
      droneEl.className = "drone-marker";
      droneEl.innerHTML = `
        <div style="
          width: 24px;
          height: 24px;
          background: hsl(var(--primary));
          border: 2px solid hsl(var(--primary-foreground));
          border-radius: 50%;
          box-shadow: 0 0 20px hsl(var(--primary)), 0 0 40px hsl(var(--primary) / 0.5);
          animation: pulse 2s infinite;
        "></div>
      `;
      droneMarker.current = new mapboxgl.Marker(droneEl)
        .setLngLat([currentPosition.longitude, currentPosition.latitude])
        .addTo(map.current);

      map.current.on("load", () => {
        setIsMapReady(true);
      });
    } catch (error) {
      console.error("Map initialization error:", error);
      setIsMapReady(false);
      setMapboxToken("");
      localStorage.removeItem("mapbox_token");
    }

    return () => {
      map.current?.remove();
    };
  }, [mapboxToken]);

  // Update drone position
  useEffect(() => {
    if (droneMarker.current) {
      droneMarker.current.setLngLat([
        currentPosition.longitude,
        currentPosition.latitude,
      ]);
    }
  }, [currentPosition]);

  // Update ping markers
  useEffect(() => {
    if (!map.current) return;

    // Clear existing markers
    pingMarkers.current.forEach((marker) => marker.remove());
    pingMarkers.current = [];

    // Add new markers
    gpsPings.forEach((ping, index) => {
      const el = document.createElement("div");
      const isSelected = ping.id === selectedPingId;
      el.innerHTML = `
        <div style="
          width: ${isSelected ? "16px" : "12px"};
          height: ${isSelected ? "16px" : "12px"};
          background: ${
            isSelected ? "hsl(var(--accent))" : "hsl(var(--secondary))"
          };
          border: 2px solid ${
            isSelected ? "hsl(var(--accent))" : "hsl(var(--muted-foreground))"
          };
          border-radius: 50%;
          opacity: ${1 - index * 0.1};
          box-shadow: ${isSelected ? "0 0 15px hsl(var(--accent))" : "none"};
        "></div>
      `;

      const marker = new mapboxgl.Marker(el)
        .setLngLat([ping.longitude, ping.latitude])
        .addTo(map.current!);

      pingMarkers.current.push(marker);
    });
  }, [gpsPings, selectedPingId]);

  // Center on selected ping
  useEffect(() => {
    if (!map.current || !selectedPingId) return;
    const ping = gpsPings.find((p) => p.id === selectedPingId);
    if (ping) {
      map.current.flyTo({
        center: [ping.longitude, ping.latitude],
        duration: 1000,
      });
    }
  }, [selectedPingId, gpsPings]);

  if (!mapboxToken) {
    return (
      <div className="tactical-panel h-full min-h-[300px] flex flex-col">
        <div className="flex items-center gap-2 mb-4">
          <Map className="w-5 h-5 text-primary" />
          <h2 className="font-display text-sm tracking-wider text-primary">
            TACTICAL MAP
          </h2>
        </div>

        <div className="flex-1 flex flex-col items-center justify-center gap-4 p-4">
          <Key className="w-12 h-12 text-muted-foreground" />
          <p className="text-sm text-muted-foreground text-center">
            Enter your Mapbox public token to enable the map.
            <br />
            <a
              href="https://mapbox.com/"
              target="_blank"
              rel="noopener noreferrer"
              className="text-primary hover:underline"
            >
              Get your token at mapbox.com
            </a>
          </p>
          <div className="flex gap-2 w-full max-w-sm">
            <Input
              value={tokenInput}
              onChange={(e) => setTokenInput(e.target.value)}
              placeholder="pk.eyJ1..."
              className="flex-1 bg-background/50 border-border/50"
            />
            <Button
              onClick={handleSetToken}
              variant="outline"
              className="border-primary text-primary"
            >
              Set Token
            </Button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="tactical-panel h-full min-h-[300px] flex flex-col">
      <div className="flex items-center justify-between mb-2">
        <div className="flex items-center gap-2">
          <Map className="w-5 h-5 text-primary" />
          <h2 className="font-display text-sm tracking-wider text-primary">
            TACTICAL MAP
          </h2>
        </div>
        <div className="flex items-center gap-2 text-xs text-muted-foreground">
          <span className="w-2 h-2 rounded-full bg-primary animate-pulse" />
          LIVE
        </div>
      </div>

      <div className="flex-1 relative rounded overflow-hidden border border-border/30">
        <div ref={mapContainer} className="absolute inset-0" />
        <div className="absolute inset-0 pointer-events-none border border-primary/20 rounded" />

        {/* Map legend */}
        <div className="absolute bottom-2 left-2 bg-background/80 backdrop-blur-sm p-2 rounded text-xs space-y-1">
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

export default DroneMap;
