import { api } from "../../../api/client";
import type { EvaluationSpec, TuneSpec } from "../../../api/specs";
import { usePace, type Pace } from "../../../domain/pace";
import { runDuration } from "../../../domain/run";
import { burnsOf } from "../tune/tuning";

/** A search flies its rounds, and then a final test that is always the same. */
export const useSearchPace = (): Pace | null =>
  usePace("tune", async (run) => {
    const [{ config }, { rows }] = await Promise.all([api.runs.get(run.id), api.runs.metrics(run.id, 0)]);
    const searching = Number(rows.at(-1)?.wall_time ?? 0);
    return { each: searching / burnsOf(config as unknown as TuneSpec), rest: Math.max(0, runDuration(run)! - searching) };
  });

export const useComparisonPace = (): Pace | null =>
  usePace("evaluate", async (run) => {
    const { contenders, flights } = (await api.runs.get(run.id)).config as unknown as EvaluationSpec;
    return { each: runDuration(run)! / (contenders.length * flights), rest: 0 };
  });
