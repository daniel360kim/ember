import { useEffect, useMemo } from "react";
import { api } from "../../api/client";
import type { Container } from "../../api/emb1";
import type { TrainingSpec, VehicleSpec } from "../../api/specs";
import type { AlgorithmSpec, NetworkCost, RunInfo, TrainingCheck } from "../../api/types";
import { useSettled } from "../../lib/dom";
import { Snapshot } from "../../state/flights";
import type { MetricsTable } from "../../state/metrics";
import { fetchQuery, useInStep, useLasting, useQuery, type Query } from "../../state/query";
import { useRuns } from "../../state/runs";
import { identity } from "../../state/vehicle";
import type { TrainingSetup } from "./setup/training";

/** Server data of this page. */

// --- a run ---------------------------------------------------------------------------------------

export type Training = TrainingSpec & { vehicle: VehicleSpec };

/** What a run was started with. Its vehicle is always inline. */
export const trainingOf = (config: Record<string, unknown> | undefined): Training | null => (config && typeof config.vehicle === "object" ? (config as unknown as Training) : null);

/** What an evaluation measures. Tilts in degrees: of the largest one of each flight the mean and what 19 of 20 stay below, and the mean of the last one. */
export interface Figures {
  cost: number;
  success_rate: number;
  tilt_mean: number;
  tilt_p95: number;
  tilt_final: number;
}

/** What a training says about itself so far. Everything is missing until its first evaluation. */
export interface TrainingResult {
  best?: Figures & { iteration: number };
  /** Others on the same flights. */
  reference?: { unguided: Figures; pid: Figures };
  iterations?: number;
  env_steps?: number;
  minutes?: number;
}

export const resultOf = (info: Pick<RunInfo, "summary">): TrainingResult => info.summary as TrainingResult;

export interface Evaluation extends Figures {
  iteration: number;
  env_steps: number;
  /** s of training until then. */
  wall_time: number;
}

/** Time spent on a training until each of its rows, s. The clock of one that was continued starts at zero again. */
export function timeSpent({ rows }: MetricsTable): number[] {
  let [before, earlier] = [0, 0];
  return rows.map(({ wall_time: at }) => {
    if (typeof at !== "number") return NaN;
    if (at < before) earlier += before;
    before = at;
    return earlier + at;
  });
}

/** Every evaluation of a run, the first one before any training. */
export function evaluationsOf(table: MetricsTable): Evaluation[] {
  const spent = timeSpent(table);
  return table.rows.flatMap((row, i): Evaluation[] => {
    const read = (key: string) => (typeof row[key] === "number" ? row[key] : NaN);
    if (typeof row.eval_cost !== "number") return [];
    return [{
      iteration: read("iteration"), env_steps: read("env_steps"), wall_time: spent[i]!, cost: row.eval_cost, success_rate: read("eval_success_rate"), tilt_mean: read("eval_tilt_mean"),
      tilt_p95: read("eval_tilt_p95"), tilt_final: read("eval_tilt_final"),
    }];
  });
}

/** Whether a stopped or failed training has some of its budget left. One without a budget in time and steps ends with its iterations. */
export function hasBudgetLeft(training: Pick<TrainingSpec, "iterations" | "max_env_steps" | "max_minutes">, { iterations = 0, env_steps = 0, minutes = 0 }: TrainingResult): boolean {
  return iterations < training.iterations && !(training.max_env_steps && env_steps >= training.max_env_steps) && !(training.max_minutes && minutes >= training.max_minutes);
}

// --- recorded flights --------------------------------------------------------------------------------

/** The flights of the evaluation after an iteration, and which one it is. */
export interface Flights {
  iteration: number;
  snapshot: Snapshot;
}

const flightsKey = (run: string, iteration: number): string => `flights:${run}/${iteration}`;
const loadFlights = async (run: string, iteration: number): Promise<Flights> => ({ iteration, snapshot: new Snapshot(await api.runs.snapshot(run, iteration)) });

/** The flights after an iteration. Those shown last stay until the next ones are there. */
export function useFlights(run: string, iteration: number | null): Query<Flights> & { stale: boolean } {
  return useInStep(iteration === null ? null : flightsKey(run, iteration), () => loadFlights(run, iteration!), run);
}

/** Asks for flights that will probably be looked at next. */
export function usePrefetch(run: string, iteration: number | null): void {
  useEffect(() => {
    if (iteration !== null) void fetchQuery(flightsKey(run, iteration), () => loadFlights(run, iteration)).catch(() => {}); // it says so when it is asked for
  }, [run, iteration]);
}

// --- policies --------------------------------------------------------------------------------------------

interface PolicyHeader {
  checkpoint: string;
  iteration: number | null;
  inputs: string[];
  sizes: number[];
  weights: number;
  period: number;
  cost: NetworkCost;
  /** Why the flight computer could not run it. */
  obstacle: string | null;
  /** rad */
  gimbal_limit: number;
  burn_time: number;
  /** Of the PD controller that comes closest near upright, nozzle angle per tilt, and per tilt rate in s: [moment][axis]. */
  gains: [number, number][][];
  /** Tilt at which it leaves the nozzle centred, rad: [moment][axis]. Null if there is none. */
  centre: (number | null)[][];
  pid_gains: [number, number];
}

/** Size of a policy, and where it turns the nozzle. */
export type Policy = Container<PolicyHeader>;

export type Checkpoint = "best.pt" | "last.pt";

/** `iteration`: the one the checkpoint is from, so that a newer one is loaded when there is one. */
export function usePolicy(run: string, checkpoint: Checkpoint, iteration: number | null): Query<Policy> {
  return useQuery(iteration === null ? null : `policy:${run}/${checkpoint}?${iteration}`, () => api.runs.policy<PolicyHeader>(run, checkpoint));
}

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
