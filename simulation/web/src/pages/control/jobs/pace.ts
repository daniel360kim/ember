import { api } from "../../../api/client";
import type { EvaluationSpec, TuneSpec } from "../../../api/specs";
import type { RunInfo, RunKind } from "../../../api/types";
import { runDuration } from "../../../domain/run";
import { useQuery } from "../../../state/query";
import { useRuns } from "../../../state/runs";
import { burnsOf } from "../tune/tuning";

/** How long a job will take on this computer, judged by the last one of its kind. */

/** What a job took: for each flight, and in addition however many there are, s. */
export interface Pace {
  each: number;
  rest: number;
}

function useLast(kind: RunKind, measure: (run: RunInfo) => Promise<Pace>): Pace | null {
  const last = useRuns(kind).find((run) => run.status === "done");
  return useQuery(last ? `pace:${last.id}` : null, () => measure(last!)).data;
}

/** A search flies its rounds, and then a final test that is always the same. */
export const useSearchPace = (): Pace | null =>
  useLast("tune", async (run) => {
    const [{ config }, { rows }] = await Promise.all([api.runs.get(run.id), api.runs.metrics(run.id, 0)]);
    const searching = Number(rows.at(-1)?.wall_time ?? 0);
    return { each: searching / burnsOf(config as unknown as TuneSpec), rest: Math.max(0, runDuration(run)! - searching) };
  });

export const useComparisonPace = (): Pace | null =>
  useLast("evaluate", async (run) => {
    const { contenders, flights } = (await api.runs.get(run.id)).config as unknown as EvaluationSpec;
    return { each: runDuration(run)! / (contenders.length * flights), rest: 0 };
  });

/** "about 40 min", as exact as a guess can be. Null without anything to go by. */
export function guessText(pace: Pace | null, flights: number): string | null {
  if (!pace) return null;
  const seconds = pace.each * flights + pace.rest;
  if (!Number.isFinite(seconds)) return null;
  if (seconds < 90) return `about ${Math.max(10, 10 * Math.round(seconds / 10))} s`;
  const minutes = seconds / 60;
  if (minutes < 10) return `about ${Math.round(minutes)} min`;
  if (minutes < 100) return `about ${5 * Math.round(minutes / 5)} min`;
  return `about ${Math.round(minutes / 60)} h`;
}
