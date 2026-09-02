import { useEffect, useState } from "react";
import type { AnalysisEvent } from "./types";

export const ANALYSIS_EVENT_NAMES = [
  "analysis.created",
  "analysis.truth_loaded",
  "analysis.ready",
  "source.verified",
  "gpu.required",
  "external_result.verified",
  "external_result.imported",
  "geometry_result.verified",
  "geometry_result.imported",
] as const;

export const TERMINAL_ANALYSIS_EVENTS = new Set([
  "analysis.ready",
  "gpu.required",
  "external_result.imported",
  "geometry_result.imported",
]);

export function useAnalysisEvents(analysisId: string | null) {
  const [events, setEvents] = useState<AnalysisEvent[]>([]);
  const [connected, setConnected] = useState(false);
  const [completed, setCompleted] = useState(false);

  useEffect(() => {
    if (!analysisId) return;
    setEvents([]);
    setCompleted(false);
    const source = new EventSource(`/api/analyses/${analysisId}/events`);
    source.onopen = () => setConnected(true);
    ANALYSIS_EVENT_NAMES.forEach((name) => {
      source.addEventListener(name, (event) => {
        const parsed = JSON.parse((event as MessageEvent).data) as AnalysisEvent;
        setEvents((current) =>
          current.some((item) => item.sequence === parsed.sequence)
            ? current
            : [...current, parsed].sort((a, b) => a.sequence - b.sequence),
        );
        if (TERMINAL_ANALYSIS_EVENTS.has(name)) {
          setCompleted(true);
          setConnected(false);
          source.close();
        }
      });
    });
    source.onerror = () => {
      setConnected(false);
      source.close();
    };
    return () => source.close();
  }, [analysisId]);

  return { events, connected, completed };
}
