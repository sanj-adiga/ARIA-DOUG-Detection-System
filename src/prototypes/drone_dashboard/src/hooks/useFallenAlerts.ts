import { useState, useEffect, useRef, useCallback } from "react";

const LIVE_DETECTIONS_URL = "http://localhost:8890/detections/";
const DEMO_DETECTIONS_URL = "http://localhost:8890/demo_detections/";
const FALLEN_DURATION_MS = 3000;
const POLL_INTERVAL_MS = 2000;

export interface FallenAlert {
  id: string;
  personId: number;
  timestamp: Date;
  confidence: number;
  latitude?: number;
  longitude?: number;
  dismissed: boolean;
  dismissedAt?: Date;
}

export function useFallenAlerts(enabled: boolean, currentPosition?: { latitude: number; longitude: number }, mode: "boxes" | "raw" = "boxes") {
  const detectionsUrl = mode === "boxes" ? LIVE_DETECTIONS_URL : DEMO_DETECTIONS_URL;
  const [alerts, setAlerts] = useState<FallenAlert[]>([
    {
      id: "test-alert-1",
      personId: 5,
      timestamp: new Date(Date.now() - 30000),
      confidence: 0.92,
      latitude: 43.00915,
      longitude: -81.27445,
      dismissed: false,
    },
  ]);

  // Track when each person first entered FALLEN state
  const fallenSince = useRef<Map<number, number>>(new Map());
  // Track which person IDs have already triggered an alert
  const alerted = useRef<Set<number>>(new Set());

  const clearAlerts = useCallback(() => {
    setAlerts([]);
    alerted.current.clear();
    fallenSince.current.clear();
  }, []);

  const dismissAlert = useCallback((alertId: string) => {
    setAlerts((prev) =>
      prev.map((alert) =>
        alert.id === alertId
          ? { ...alert, dismissed: true, dismissedAt: new Date() }
          : alert
      )
    );
  }, []);

  const toggleAlert = useCallback((alertId: string) => {
    setAlerts((prev) =>
      prev.map((alert) =>
        alert.id === alertId
          ? { ...alert, dismissed: !alert.dismissed, dismissedAt: alert.dismissed ? undefined : new Date() }
          : alert
      )
    );
  }, []);

  useEffect(() => {
    if (!enabled) {
      fallenSince.current.clear();
      return;
    }

    let alive = true;

    const tick = async () => {
      try {
        const res = await fetch(detectionsUrl, { cache: "no-store" });
        if (!res.ok || !alive) return;
        const data = await res.json();

        const now = Date.now();
        const persons: { id: number; label: string; confidence: number }[] =
          data.persons ?? [];

        const currentFallenIds = new Set<number>();

        for (const p of persons) {
          if (p.label === "FALLEN") {
            currentFallenIds.add(p.id);

            if (!fallenSince.current.has(p.id)) {
              fallenSince.current.set(p.id, now);
            }

            const elapsed = now - fallenSince.current.get(p.id)!;
            if (elapsed >= FALLEN_DURATION_MS && !alerted.current.has(p.id)) {
              alerted.current.add(p.id);
              setAlerts((prev) => [
                {
                  id: `fallen-${p.id}-${now}`,
                  personId: p.id,
                  timestamp: new Date(),
                  confidence: p.confidence,
                  latitude: currentPosition?.latitude,
                  longitude: currentPosition?.longitude,
                  dismissed: false,
                },
                ...prev,
              ]);
            }
          }
        }

        // Remove people who are no longer FALLEN from the tracker
        for (const pid of fallenSince.current.keys()) {
          if (!currentFallenIds.has(pid)) {
            fallenSince.current.delete(pid);
          }
        }
      } catch {
        // silently ignore fetch errors
      }
    };

    tick();
    const interval = setInterval(tick, POLL_INTERVAL_MS);

    return () => {
      alive = false;
      clearInterval(interval);
    };
  }, [enabled, currentPosition, detectionsUrl]);

  return { alerts, clearAlerts, dismissAlert, toggleAlert };
}
