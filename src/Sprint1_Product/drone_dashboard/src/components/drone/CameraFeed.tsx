import React, { useState, useEffect } from "react";
import { Circle, VideoOff, Maximize2 } from "lucide-react";
import { cn } from "@/lib/utils";

const VIDEO_URL = "http://10.42.0.1:8000/video";

interface CameraFeedProps {
  isConnected: boolean;
  className?: string;
}

const CameraFeed: React.FC<CameraFeedProps> = ({ isConnected, className }) => {
  const [timestamp, setTimestamp] = useState(new Date());

  useEffect(() => {
    const interval = setInterval(() => setTimestamp(new Date()), 1000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div className={cn("relative w-full h-full overflow-hidden scanline", className)}>
      {/* Grid overlay */}
      <div className="absolute inset-0 grid-bg opacity-30 pointer-events-none" />

      {isConnected ? (
        <>
          {/* Actual video stream */}
          <img
            src={VIDEO_URL}
            alt="Drone camera feed"
            className="absolute inset-0 w-full h-full object-cover"
          />

          {/* HUD overlay (crosshair, brackets, etc.) */}
          <div className="absolute inset-0 pointer-events-none">
            {/* Crosshair */}
            <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2">
              <div className="w-20 h-20 border border-primary/50 rounded-full" />
              <div className="absolute top-1/2 left-0 right-0 h-px bg-primary/30" />
              <div className="absolute left-1/2 top-0 bottom-0 w-px bg-primary/30" />
              <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-2 h-2 bg-primary rounded-full" />
            </div>

            {/* Corner brackets */}
            <div className="absolute top-4 left-4 w-8 h-8 border-t-2 border-l-2 border-primary/60" />
            <div className="absolute top-4 right-4 w-8 h-8 border-t-2 border-r-2 border-primary/60" />
            <div className="absolute bottom-4 left-4 w-8 h-8 border-b-2 border-l-2 border-primary/60" />
            <div className="absolute bottom-4 right-4 w-8 h-8 border-b-2 border-r-2 border-primary/60" />
          </div>

          {/* Recording indicator */}
          <div className="absolute top-4 left-12 flex items-center gap-2">
            <Circle className="w-3 h-3 fill-destructive text-destructive animate-pulse" />
            <span className="text-xs text-destructive font-semibold">REC</span>
          </div>

          {/* Timestamp */}
          <div className="absolute bottom-4 left-12 text-xs text-primary font-mono">
            {timestamp.toLocaleTimeString("en-US", { hour12: false })}
          </div>

          {/* Resolution */}
          <div className="absolute bottom-4 right-12 text-xs text-primary font-mono">
            1920x1080 @ 30fps
          </div>

          {/* (Optional) camera control button */}
          <button className="absolute top-4 right-4 p-2 hover:bg-primary/10 rounded transition-colors">
            <Maximize2 className="w-4 h-4 text-primary" />
          </button>
        </>
      ) : (
        <div className="absolute inset-0 flex items-center justify-center bg-background/40">
          <div className="text-center">
            <VideoOff className="w-16 h-16 text-destructive/50 mx-auto mb-2" />
            <p className="text-destructive text-sm">No Signal</p>
            <p className="text-muted-foreground text-xs mt-1">
              Waiting for connection...
            </p>
          </div>
        </div>
      )}
    </div>
  );
};

export default CameraFeed;
