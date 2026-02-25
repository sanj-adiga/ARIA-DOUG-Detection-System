import React, { useMemo } from 'react';
import HudPanel from './HudPanel';
import { Navigation2, MapPin } from 'lucide-react';

interface GpsPing {
  id: string;
  latitude: number;
  longitude: number;
  timestamp: Date;
  altitude?: number;
}

interface GpsCompassProps {
  currentPosition: { latitude: number; longitude: number } | null;
  latestPing: GpsPing | null;
  heading: number;
}

const GpsCompass: React.FC<GpsCompassProps> = ({ 
  currentPosition, 
  latestPing,
  heading 
}) => {
  // Calculate bearing to ping
  const bearingToPing = useMemo(() => {
    if (!currentPosition || !latestPing) return null;
    
    const lat1 = currentPosition.latitude * Math.PI / 180;
    const lat2 = latestPing.latitude * Math.PI / 180;
    const deltaLon = (latestPing.longitude - currentPosition.longitude) * Math.PI / 180;
    
    const y = Math.sin(deltaLon) * Math.cos(lat2);
    const x = Math.cos(lat1) * Math.sin(lat2) - Math.sin(lat1) * Math.cos(lat2) * Math.cos(deltaLon);
    
    let bearing = Math.atan2(y, x) * 180 / Math.PI;
    bearing = (bearing + 360) % 360;
    
    return bearing;
  }, [currentPosition, latestPing]);

  // Calculate distance to ping (in km)
  const distanceToPing = useMemo(() => {
    if (!currentPosition || !latestPing) return null;
    
    const R = 6371; // Earth's radius in km
    const lat1 = currentPosition.latitude * Math.PI / 180;
    const lat2 = latestPing.latitude * Math.PI / 180;
    const deltaLat = (latestPing.latitude - currentPosition.latitude) * Math.PI / 180;
    const deltaLon = (latestPing.longitude - currentPosition.longitude) * Math.PI / 180;
    
    const a = Math.sin(deltaLat/2) * Math.sin(deltaLat/2) +
              Math.cos(lat1) * Math.cos(lat2) *
              Math.sin(deltaLon/2) * Math.sin(deltaLon/2);
    const c = 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1-a));
    
    return R * c;
  }, [currentPosition, latestPing]);

  const compassDirections = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];

  return (
    <HudPanel title="GPS Compass" className="h-full">
      <div className="flex flex-col items-center">
        {/* Compass container */}
        <div className="relative w-48 h-48">
          {/* Outer ring */}
          <div className="absolute inset-0 rounded-full border-2 border-primary/40" />
          <div className="absolute inset-2 rounded-full border border-primary/20" />
          
          {/* Compass markings */}
          <div 
            className="absolute inset-0 transition-transform duration-300"
            style={{ transform: `rotate(${-heading}deg)` }}
          >
            {/* Direction markers */}
            {compassDirections.map((dir, index) => {
              const angle = index * 45;
              return (
                <div
                  key={dir}
                  className="absolute left-1/2 top-1/2 -translate-x-1/2"
                  style={{
                    transform: `rotate(${angle}deg) translateY(-88px)`,
                    transformOrigin: 'center center'
                  }}
                >
                  <span 
                    className={`text-xs font-display ${dir === 'N' ? 'text-destructive font-bold' : 'text-primary/70'}`}
                    style={{ transform: `rotate(${-angle + heading}deg)`, display: 'block' }}
                  >
                    {dir}
                  </span>
                </div>
              );
            })}
            
            {/* Degree ticks */}
            {Array.from({ length: 36 }).map((_, i) => (
              <div
                key={i}
                className="absolute left-1/2 top-1/2 w-px bg-primary/30"
                style={{
                  height: i % 3 === 0 ? '8px' : '4px',
                  transform: `rotate(${i * 10}deg) translateY(-92px)`,
                  transformOrigin: 'center center'
                }}
              />
            ))}
          </div>
          
          {/* Center point */}
          <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-3 h-3 bg-primary rounded-full glow-primary" />
          
          {/* Ping direction indicator */}
          {bearingToPing !== null && (
            <div 
              className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 transition-transform duration-500"
              style={{ transform: `translate(-50%, -50%) rotate(${bearingToPing - heading}deg)` }}
            >
              <div className="flex flex-col items-center">
                <Navigation2 className="w-8 h-8 text-success fill-success/30 -mt-16" />
              </div>
            </div>
          )}
          
          {/* Heading indicator (fixed at top) */}
          <div className="absolute top-0 left-1/2 -translate-x-1/2 -translate-y-1">
            <div className="w-0 h-0 border-l-[8px] border-r-[8px] border-b-[12px] border-l-transparent border-r-transparent border-b-accent" />
          </div>
        </div>
        
        {/* Heading readout */}
        <div className="mt-4 text-center">
          <div className="text-3xl font-display text-primary glow-text">
            {heading.toFixed(0)}°
          </div>
          <div className="text-xs text-muted-foreground uppercase tracking-wider mt-1">
            Heading
          </div>
        </div>
        
        {/* Ping info */}
        {latestPing && (
          <div className="mt-4 w-full p-3 bg-secondary/50 rounded border border-success/30">
            <div className="flex items-center gap-2 mb-2">
              <MapPin className="w-4 h-4 text-success" />
              <span className="text-xs text-success uppercase tracking-wider">Latest Ping</span>
            </div>
            <div className="grid grid-cols-2 gap-2 text-xs">
              <div>
                <span className="text-muted-foreground">Bearing:</span>
                <span className="text-primary ml-2">{bearingToPing?.toFixed(1)}°</span>
              </div>
              <div>
                <span className="text-muted-foreground">Distance:</span>
                <span className="text-primary ml-2">
                  {distanceToPing !== null ? 
                    distanceToPing < 1 ? 
                      `${(distanceToPing * 1000).toFixed(0)}m` : 
                      `${distanceToPing.toFixed(2)}km` 
                    : '--'}
                </span>
              </div>
            </div>
          </div>
        )}
      </div>
    </HudPanel>
  );
};

export default GpsCompass;
