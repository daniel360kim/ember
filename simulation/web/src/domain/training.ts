import { api } from "../api/client";
import type { Container } from "../api/emb1";
import type { TrainingSpec, VehicleSpec } from "../api/specs";
import type { NetworkCost, RunInfo } from "../api/types";
import { formatNumber } from "../lib/format";
import type { MetricsTable } from "../state/metrics";
import { fetchQuery, useQuery, type Query } from "../state/query";

/** What the application knows about trainings and the policies that come out of them, for every page that shows, flies or exports one. */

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
  /** What a flight has to be to count as a success; older trainings do not say. */
  goal?: "held" | "landed";
  best?: Figures & { iteration: number };
  /** Others on the same flights. */
  reference?: { unguided: Figures; pid: Figures };
  iterations?: number;
  env_steps?: number;
  minutes?: number;
}

export const resultOf = (info: Pick<RunInfo, "summary">): TrainingResult => info.summary as TrainingResult;

/** How many flights of its evaluation the best policy brings through: "97.2 % held". */
export const successText = ({ best, goal }: TrainingResult): string => (best ? `${percentText(best.success_rate)} % ${goal ?? "reach the goal"}` : "");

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

// --- policies --------------------------------------------------------------------------------------------

export type Checkpoint = "best.pt" | "last.pt";

/** What the evaluation of a saved policy has measured, and the iteration it is from. */
export type SavedPolicy = Figures & { iteration: number };

/** The policies that a training keeps, as far as there are any: the best one so far, and the newest. */
export function savedPolicies(info: Pick<RunInfo, "summary">, evaluations: readonly Evaluation[]): Record<Checkpoint, SavedPolicy | null> {
  const best = resultOf(info).best ?? null;
  return { "best.pt": best, "last.pt": evaluations.at(-1) ?? best };
}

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

/** `iteration`: the one the checkpoint is from, so that a newer one is loaded when there is one. */
export function usePolicy(run: string, checkpoint: Checkpoint, iteration: number | null): Query<Policy> {
  return useQuery(iteration === null ? null : `policy:${run}/${checkpoint}?${iteration}`, () => api.runs.policy<PolicyHeader>(run, checkpoint));
}

/** How other runs name a policy: a run stands for its best one, any other needs its file. `folder`: where the runs are. */
export const sourceIn = (folder: string, run: string, checkpoint: Checkpoint): string => (checkpoint === "best.pt" ? run : `${folder}/${run}/checkpoints/${checkpoint}`);

export const sourceOf = async (run: string, checkpoint: Checkpoint): Promise<string> => sourceIn((await fetchQuery("meta", api.meta)).runs, run, checkpoint);

export const policyName = (run: Pick<RunInfo, "name">, checkpoint: Checkpoint): string => (checkpoint === "best.pt" ? run.name : `${run.name}, last policy`);

/** A share in percent, without the unit. Near the top one more digit counts. */
export const percentText = (share: number): string => formatNumber(100 * share, share >= 0.95 && share < 1 ? 3 : 2);

/** The cost of a policy as a multiple of what the PID costs on the same flights. */
export const costText = (cost: number, pid: number): string => `cost ${formatNumber(cost / pid, 2)} × PID`;
