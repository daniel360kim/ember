import { useMemo } from "react";
import { api } from "../../api/client";
import type { VehicleSpec } from "../../api/specs";
import type { AlgorithmSpec, RunInfo, TrainingCheck } from "../../api/types";
import { resultOf, type Figures } from "../../domain/training";
import { useSettled } from "../../lib/dom";
import { useLasting, useQuery, type Query } from "../../state/query";
import { useRuns } from "../../state/runs";
import { identity } from "../../state/vehicle";
import type { TrainingSetup } from "./setup/training";

/** Server data of this page. What other pages know about trainings, too, is in domain/training.ts. */

// --- before it starts ------------------------------------------------------------------------------------------

/** ms without a change before the server is asked. Building a training takes it a second. */
const PAUSE = 500;

/** What the server says about settings, a moment after the last change. The answer before stays meanwhile. */
export function useCheck(training: TrainingSetup, vehicle: VehicleSpec | null): Query<TrainingCheck> {
  const { name: _, ...settings } = training;
  // Budgets and evaluations change nothing about it, except where an algorithm divides the rockets among its candidates.
  const relevant = JSON.stringify([settings.task, settings.policy, settings.algorithm, settings.randomization, settings.estimator, settings.num_envs, settings.sim_dt, settings.init_from]);
  const key = useSettled(vehicle && `check:${identity(vehicle)}:${relevant}`, PAUSE);
  return useLasting(useQuery(key, () => api.trainings.check({ ...training, vehicle: vehicle! })), "check");
}

/** A training of this workspace that used an algorithm, with its result. */
export interface Experience {
  info: RunInfo;
  best: Figures;
  /** On the same flights. */
  pid: Figures;
}

/** The best training with every algorithm for this rocket and task. */
export function useExperience(vehicle: string, task: string): Partial<Record<AlgorithmSpec["type"], Experience>> {
  const runs = useRuns("train");
  const finished = runs.filter((r) => resultOf(r).best).map((r) => r.id).join();
  const { data } = useQuery(`algorithms:${finished}`, api.trainings.algorithms);
  return useMemo(() => {
    const known: Partial<Record<AlgorithmSpec["type"], Experience>> = {};
    for (const [algorithm, rows] of Object.entries(data ?? {})) {
      for (const { id, vehicle: name, task: type } of rows) {
        const info = runs.find((r) => r.id === id);
        const { best, reference } = info ? resultOf(info) : {};
        if (!info || !best || !reference || name !== vehicle || type !== task) continue;
        const found = { info, best, pid: reference.pid };
        const before = known[algorithm as AlgorithmSpec["type"]];
        // Costs depend on the weights and the flights. What they are next to the PID can be compared.
        if (!before || found.best.cost / found.pid.cost < before.best.cost / before.pid.cost) known[algorithm as AlgorithmSpec["type"]] = found;
      }
    }
    return known;
  }, [data, runs, vehicle, task]);
}
