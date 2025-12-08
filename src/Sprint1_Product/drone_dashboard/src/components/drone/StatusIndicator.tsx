import React from 'react';
import { cn } from '@/lib/utils';

interface StatusIndicatorProps {
  label: string;
  value: string | number;
  status?: 'good' | 'warning' | 'danger' | 'neutral';
  icon?: React.ReactNode;
}

const StatusIndicator: React.FC<StatusIndicatorProps> = ({
  label,
  value,
  status = 'neutral',
  icon
}) => {
  const statusColors = {
    good: 'text-success',
    warning: 'text-warning',
    danger: 'text-destructive animate-blink',
    neutral: 'text-primary'
  };

  const dotColors = {
    good: 'bg-success glow-success',
    warning: 'bg-warning',
    danger: 'bg-destructive glow-danger',
    neutral: 'bg-primary'
  };

  return (
    <div className="flex items-center gap-3 px-3 py-2 bg-secondary/50 rounded border border-primary/20">
      <div className={cn("w-2 h-2 rounded-full", dotColors[status])} />
      {icon && <span className={cn("text-sm", statusColors[status])}>{icon}</span>}
      <div className="flex-1">
        <div className="text-[10px] uppercase tracking-wider text-muted-foreground">
          {label}
        </div>
        <div className={cn("text-sm font-semibold", statusColors[status])}>
          {value}
        </div>
      </div>
    </div>
  );
};

export default StatusIndicator;
