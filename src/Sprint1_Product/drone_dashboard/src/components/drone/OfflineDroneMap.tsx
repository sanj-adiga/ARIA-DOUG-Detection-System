import React, { useMemo, useEffect } from "react";
import { MapContainer, TileLayer, Marker, Polyline, useMap } from "react-leaflet";
import L from "leaflet";

type GpsPing = {
  id: string;
  latitude: number;
  longitude: number;
  timestamp: Date;
  altitude?: number;
};

type Props = {
  currentPosition: { latitude: number; longitude: number };
  gpsPings: GpsPing[];
  selectedPingId: string;
};

delete (L.Icon.Default.prototype as any)._getIconUrl;
L.Icon.Default.mergeOptions({
  iconRetinaUrl: new URL("leaflet/dist/images/marker-icon-2x.png", import.meta.url).toString(),
  iconUrl: new URL("leaflet/dist/images/marker-icon.png", import.meta.url).toString(),
  shadowUrl: new URL("leaflet/dist/images/marker-shadow.png", import.meta.url).toString(),
});

const TILE_URL = "http://10.42.0.1:8000/tiles/{z}/{x}/{y}.png";

const DEFAULT_ZOOM = 17;

function Recenter({ center, zoom }: { center: [number, number]; zoom: number }) {
  const map = useMap();

  useEffect(() => {
    map.setView(center, zoom, { animate: true });
    setTimeout(() => map.invalidateSize(), 0);
  }, [map, center[0], center[1], zoom]);

  return null;
}

const OfflineDroneMap: React.FC<Props> = ({ currentPosition, gpsPings }) => {
  const position: [number, number] = [currentPosition.latitude, currentPosition.longitude];

  const trail = useMemo(
    () => gpsPings.map((p) => [p.latitude, p.longitude] as [number, number]),
    [gpsPings]
  );

  return (
    <div className="w-full h-full rounded-xl overflow-hidden border border-border">
      <MapContainer
        center={position}
        zoom={DEFAULT_ZOOM}
        style={{ width: "100%", height: "100%" }}
      >
        <Recenter center={position} zoom={DEFAULT_ZOOM} />

        <TileLayer url={TILE_URL} noWrap />

        <Marker position={position} />

        {trail.length >= 2 && <Polyline positions={trail} />}
      </MapContainer>
    </div>
  );
};

export default OfflineDroneMap;
