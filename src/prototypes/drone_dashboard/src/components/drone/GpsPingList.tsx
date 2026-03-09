import React, { useState } from 'react';
import HudPanel from './HudPanel';
import QRCodeModal from './QRCodeModal';
import { MapPin, Clock, Mountain, QrCode } from 'lucide-react';
import { cn } from '@/lib/utils';

interface GpsPing {
  id: string;
  latitude: number;
  longitude: number;
  timestamp: Date;
  altitude?: number;
}

interface GpsPingListProps {
  pings: GpsPing[];
  selectedPingId?: string;
  onSelectPing: (ping: GpsPing) => void;
}

const GpsPingList: React.FC<GpsPingListProps> = ({
  pings,
  selectedPingId,
  onSelectPing
}) => {
  const [qrModalOpen, setQrModalOpen] = useState(false);
  const [selectedQrPing, setSelectedQrPing] = useState<GpsPing | null>(null);

  const formatCoord = (val: number, isLat: boolean) => {
    const dir = isLat ? (val >= 0 ? 'N' : 'S') : (val >= 0 ? 'E' : 'W');
    return `${Math.abs(val).toFixed(6)}° ${dir}`;
  };

  const handleQRClick = (e: React.MouseEvent, ping: GpsPing) => {
    e.stopPropagation();
    setSelectedQrPing(ping);
    setQrModalOpen(true);
  };

  return (
    <>
      <HudPanel title="GPS Pings" className="h-full">
        <div className="space-y-2 max-h-[300px] overflow-y-auto scrollbar-thin">
          {pings.length === 0 ? (
            <div className="text-center py-8 text-muted-foreground">
              <MapPin className="w-8 h-8 mx-auto mb-2 opacity-50" />
              <p className="text-sm">No pings received</p>
              <p className="text-xs mt-1">Waiting for GPS data...</p>
            </div>
          ) : (
            pings.map((ping, index) => (
              <button
                key={ping.id}
                onClick={() => onSelectPing(ping)}
                className={cn(
                  "w-full p-3 rounded border text-left transition-all",
                  selectedPingId === ping.id
                    ? "border-success bg-success/10 glow-success"
                    : "border-primary/20 bg-secondary/30 hover:border-primary/40 hover:bg-secondary/50"
                )}
              >
                <div className="flex items-start justify-between mb-2">
                  <div className="flex items-center gap-2">
                    <div className={cn(
                      "w-2 h-2 rounded-full",
                      index === 0 ? "bg-success animate-pulse" : "bg-primary/50"
                    )} />
                    <span className="text-xs font-display text-primary">
                      PING #{pings.length - index}
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    {index === 0 && (
                      <span className="text-[10px] px-2 py-0.5 bg-success/20 text-success rounded uppercase">
                        Latest
                      </span>
                    )}
                    <button
                      onClick={(e) => handleQRClick(e, ping)}
                      className="p-1 rounded hover:bg-primary/20 transition-colors"
                      title="Share via QR code"
                    >
                      <QrCode className="w-4 h-4 text-primary" />
                    </button>
                  </div>
                </div>

                <div className="space-y-1 text-xs">
                  <div className="flex items-center gap-2 text-muted-foreground">
                    <MapPin className="w-3 h-3" />
                    <span className="text-foreground/80">
                      {formatCoord(ping.latitude, true)}
                    </span>
                  </div>
                  <div className="flex items-center gap-2 text-muted-foreground pl-5">
                    <span className="text-foreground/80">
                      {formatCoord(ping.longitude, false)}
                    </span>
                  </div>
                  {ping.altitude !== undefined && (
                    <div className="flex items-center gap-2 text-muted-foreground">
                      <Mountain className="w-3 h-3" />
                      <span className="text-foreground/80">{ping.altitude.toFixed(1)}m</span>
                    </div>
                  )}
                  <div className="flex items-center gap-2 text-muted-foreground">
                    <Clock className="w-3 h-3" />
                    <span className="text-foreground/60">
                      {ping.timestamp.toLocaleTimeString('en-US', { hour12: false })}
                    </span>
                  </div>
                </div>
              </button>
            ))
          )}
        </div>
      </HudPanel>

      {selectedQrPing && (
        <QRCodeModal
          isOpen={qrModalOpen}
          onClose={() => setQrModalOpen(false)}
          latitude={selectedQrPing.latitude}
          longitude={selectedQrPing.longitude}
          altitude={selectedQrPing.altitude}
        />
      )}
    </>
  );
};

export default GpsPingList;
