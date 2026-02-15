import React, { useMemo, useEffect } from "react";
import { MapContainer, TileLayer, Marker, Polyline, Popup, useMap } from "react-leaflet";
import L from "leaflet";

type GpsPing = {
  id: string;
  latitude: number;
  longitude: number;
  timestamp: Date;
  altitude?: number;
};

type ManualMarker = {
  id: string;
  latitude: number;
  longitude: number;
  timestamp: Date;
};

type Props = {
  currentPosition: { latitude: number; longitude: number };
  gpsPings: GpsPing[];
  manualMarkers: ManualMarker[];
  selectedPingId: string;
};

delete (L.Icon.Default.prototype as any)._getIconUrl;
L.Icon.Default.mergeOptions({
  iconRetinaUrl: new URL("leaflet/dist/images/marker-icon-2x.png", import.meta.url).toString(),
  iconUrl: new URL("leaflet/dist/images/marker-icon.png", import.meta.url).toString(),
  shadowUrl: new URL("leaflet/dist/images/marker-shadow.png", import.meta.url).toString(),
});

const TILE_URL = "http://10.0.0.191:8000/tiles/{z}/{x}/{y}.png";
const DEFAULT_ZOOM = 17;

function Recenter({ center, zoom }: { center: [number, number]; zoom: number }) {
  const map = useMap();

  useEffect(() => {
    map.setView(center, zoom, { animate: true });
    // Helps when the container appears/disappears or resizes
    setTimeout(() => map.invalidateSize(), 0);
  }, [map, center[0], center[1], zoom]);

  return null;
}

const OfflineDroneMap: React.FC<Props> = ({
  currentPosition,
  gpsPings,
  manualMarkers,
}) => {
  const position: [number, number] = [currentPosition.latitude, currentPosition.longitude];

  const trail = useMemo(
    () => gpsPings.map((p) => [p.latitude, p.longitude] as [number, number]),
    [gpsPings]
  );

  return (
    <div className="w-full h-full rounded-xl overflow-hidden border border-border">
      <MapContainer center={position} zoom={DEFAULT_ZOOM} style={{ width: "100%", height: "100%" }}>
        <Recenter center={position} zoom={DEFAULT_ZOOM} />

        <TileLayer url={TILE_URL} noWrap />

        {/* Drone current position */}
        <Marker position={position}>
          <Popup>
            <div style={{ fontSize: 12 }}>
              <div><b>Drone</b></div>
              <div>{position[0].toFixed(6)}, {position[1].toFixed(6)}</div>
            </div>
          </Popup>
        </Marker>

        {/* Manual markers */}
        {manualMarkers.map((m) => (
          <Marker key={m.id} position={[m.latitude, m.longitude]}>
            <Popup>
              <div style={{ fontSize: 12 }}>
                <div><b>Marker</b></div>
                <div>{m.latitude.toFixed(6)}, {m.longitude.toFixed(6)}</div>
                <div>{m.timestamp.toLocaleString()}</div>
              </div>
            </Popup>
          </Marker>
        ))}

        {/* Trail polyline (optional) */}
        {trail.length >= 2 && <Polyline positions={trail} />}
      </MapContainer>
    </div>
  );
};

export default OfflineDroneMap;
