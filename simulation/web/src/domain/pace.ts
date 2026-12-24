import type { RunInfo, RunKind } from "../api/types";
import { useQuery } from "../state/query";
import { useRuns } from "../state/runs";

/** How long a job will take on this computer, judged by the last one of its kind. */

/** What a job took: for each flight or design, and in addition however many there are, s. */
export interface Pace {
  each: number;
  rest: number;
}

export function usePace(kind: RunKind, measure: (run: RunInfo) => Pace | Promise<Pace>): Pace | null {
  const last = useRuns(kind).find((run) => run.status === "done");
  return useQuery(last ? `pace:${last.id}` : null, async () => measure(last!)).data;
}

/** "about 40 min", as exact as a guess can be. Null without anything to go by. */
export function guessText(pace: Pace | null, count: number): string | null {
  if (!pace) return null;
  const seconds = pace.each * count + pace.rest;
  if (!Number.isFinite(seconds)) return null;
  if (seconds < 90) return `about ${Math.max(10, 10 * Math.round(seconds / 10))} s`;
  const minutes = seconds / 60;
  if (minutes < 10) return `about ${Math.round(minutes)} min`;
  if (minutes < 100) return `about ${5 * Math.round(minutes / 5)} min`;
  return `about ${Math.round(minutes / 60)} h`;
}
