import React from 'react';
import { cn } from '@/lib/utils';

interface HudPanelProps {
  title: string;
  children: React.ReactNode;
  className?: string;
  cornerAccent?: boolean;
}

const HudPanel: React.FC<HudPanelProps> = ({ 
  title, 
  children, 
  className,
  cornerAccent = true 
}) => {
  return (
    <div className={cn(
      "relative hud-border rounded-lg bg-card/80 backdrop-blur-sm overflow-hidden",
      className
    )}>
      {/* Corner accents */}
      {cornerAccent && (
        <>
          <div className="absolute top-0 left-0 w-4 h-4 border-t-2 border-l-2 border-primary" />
          <div className="absolute top-0 right-0 w-4 h-4 border-t-2 border-r-2 border-primary" />
          <div className="absolute bottom-0 left-0 w-4 h-4 border-b-2 border-l-2 border-primary" />
          <div className="absolute bottom-0 right-0 w-4 h-4 border-b-2 border-r-2 border-primary" />
        </>
      )}
      
      {/* Header */}
      <div className="px-4 py-2 border-b border-primary/30 bg-primary/5">
        <h3 className="font-display text-xs uppercase tracking-widest text-primary glow-text">
          {title}
        </h3>
      </div>
      
      {/* Content */}
      <div className="p-4">
        {children}
      </div>
    </div>
  );
};

export default HudPanel;
