import type { AlgorithmSpec } from "../../../api/types";
import type { LineSeries, Limit } from "../../../charts";
import { MAIN_COLOR } from "../../../domain/overlay";
import { timeSpent, type Figures, type TrainingResult } from "../../../domain/training";
import { withAlpha } from "../../../lib/theme";
import type { UnitMeta } from "../../../lib/units";
import type { MetricsTable } from "../../../state/metrics";

/** Learning curves: what is drawn of one training, or of several over each other. */

/** What trainings are compared by: iterations, control steps of all rockets together, or time. */
export type Axis = "iteration" | "env_steps" | "wall_time";

export const AXES: { value: Axis; label: string; hint: string }[] = [
  { value: "iteration", label: "Iterations", hint: "How often the policy was changed. An iteration is more work for some algorithms than for others." },
  { value: "env_steps", label: "Steps", hint: "Control steps flown by all rockets together: how many flights it takes" },
  { value: "wall_time", label: "Time", hint: "Time on the computer it ran on" },
];

interface Curve {
  x: number[];
  y: number[];
}

/** The rows that have a value, along an axis. */
export function curveOf(table: MetricsTable, axis: Axis, key: string): Curve {
  const curve: Curve = { x: [], y: [] };
  const spent = axis === "wall_time" ? timeSpent(table) : null;
  table.rows.forEach((row, i) => {
    const [at, value] = [spent ? spent[i] : row[axis], row[key]];
    if (typeof at !== "number" || Number.isNaN(at) || typeof value !== "number") return;
    curve.x.push(at);
    curve.y.push(value);
  });
  return curve;
}

/** How far a training has got on an axis. */
export const lastOf = (table: MetricsTable, axis: Axis): number => {
  const at = axis === "wall_time" ? timeSpent(table).at(-1) : table.rows.at(-1)?.[axis];
  return typeof at === "number" && Number.isFinite(at) ? at : 0;
};

// --- the usual charts ---------------------------------------------------------------------------------

export interface CurvePlan {
  id: string;
  title: string;
  unit?: UnitMeta;
  /** Column of the evaluations. */
  evaluated: string;
  /** Column of the flights that it learns from. They start at reduced difficulty and stray from the policy on purpose. */
  flown?: string;
  /** The same figure of the PID and of the rocket without control. */
  figure: keyof Figures;
  /** Spans orders of magnitude. */
  log?: boolean;
  range?: [number | null, number | null];
}

const PERCENT: UnitMeta = { unit: "", display_unit: "%", display_scale: 100 };
const DEGREES: UnitMeta = { unit: "deg" };

/** What every training is judged by. `landing`: it brings rockets down instead of holding them upright. */
export const plansFor = (landing: boolean): CurvePlan[] => [
  { id: "cost", title: "Cost of a flight", evaluated: "eval_cost", flown: "cost", figure: "cost", log: true },
  { id: "success", title: landing ? "Landed" : "Held to burnout", unit: PERCENT, evaluated: "eval_success_rate", flown: "success_rate", figure: "success_rate", range: [0, 1] },
  { id: "tilt", title: "Tilt of 19 in 20", unit: DEGREES, evaluated: "eval_tilt_p95", figure: "tilt_p95", range: [0, null] },
];

/** Training and evaluations of one run. */
export function ownSeries(table: MetricsTable, { evaluated, flown, unit }: CurvePlan): LineSeries[] {
  const [tried, tested] = [flown ? curveOf(table, "iteration", flown) : null, curveOf(table, "iteration", evaluated)];
  return [
    ...(tried && tried.x.length > 0 ? [{ id: "flown", label: "learning", ...tried, unit, color: withAlpha(MAIN_COLOR, 0.42) }] : []),
    ...(tested.x.length > 0 ? [{ id: "evaluated", label: "evaluation", ...tested, unit, color: MAIN_COLOR }] : []),
  ];
}

/** A run among several. */
export interface Drawn {
  id: string;
  name: string;
  color: string;
  table: MetricsTable;
}

/** The evaluations of several runs. */
export const sharedSeries = (runs: readonly Drawn[], { evaluated, unit }: CurvePlan, axis: Axis): LineSeries[] =>
  runs.flatMap(({ id, name, color, table }) => {
    const curve = curveOf(table, axis, evaluated);
    return curve.x.length > 0 ? [{ id, label: name, ...curve, unit, color }] : [];
  });

/** The PID and the rocket without control, as far as they flew. */
export function referenceLimits({ reference }: TrainingResult, { figure, unit }: CurvePlan): Limit[] {
  if (!reference) return [];
  const line = (label: string, { [figure]: y }: Figures): Limit => ({ y, label, unit });
  return [line("PID", reference.pid), line("unguided", reference.unguided)];
}

/** First point of the evaluations from which on a run was as good as a reference; null if it never was. */
export function reached(table: MetricsTable, axis: Axis, cost: number): number | null {
  const { x, y } = curveOf(table, axis, "eval_cost");
  const i = y.findIndex((v) => v <= cost);
  return i < 0 ? null : x[i]!;
}

// --- what the algorithm says about itself ------------------------------------------------------------------

export interface InnerPlan {
  key: string;
  title: string;
  /** How to read it. */
  note: string;
  log?: boolean;
}

const LOSS_OF_CRITIC = "How wrong the critic is, as a share of what there is to explain. Well below 1 it is a guide; near 1 it knows nothing.";
const GRADIENT = "Before it is cut to its limit. When it grows by orders of magnitude, the horizon is too long.";
const STEP = "How far the policy moves along the gradient.";

const INNER: Record<AlgorithmSpec["type"], InnerPlan[]> = {
  bptt: [
    { key: "loss", title: "Loss", note: "Cost of a window or a whole flight, whose gradient the policy follows." },
    { key: "gradient_norm", title: "Length of the gradient", note: GRADIENT, log: true },
    { key: "learning_rate", title: "Step size", note: STEP },
  ],
  shac: [
    { key: "actor_loss", title: "Loss of the policy", note: "Cost of a window and what the critic expects after it." },
    { key: "critic_loss", title: "Error of the critic", note: LOSS_OF_CRITIC, log: true },
    { key: "gradient_norm", title: "Length of the gradient", note: GRADIENT, log: true },
    { key: "learning_rate", title: "Step size", note: STEP },
  ],
  ppo: [
    { key: "critic_loss", title: "Error of the critic", note: LOSS_OF_CRITIC, log: true },
    { key: "kl", title: "Change of the policy", note: "Divergence from the policy that flew. The step size follows it to keep it near the target." },
    { key: "std", title: "Exploration", note: "How far commands stray from the policy. It falls as the policy gets sure." },
    { key: "learning_rate", title: "Step size", note: "Adapted all the time to the change of the policy.", log: true },
  ],
  sac: [
    { key: "critic_loss", title: "Error of the critics", note: "Should fall. If it rises without end, the critics chase their own opinion.", log: true },
    { key: "entropy", title: "Randomness", note: "Settles near its target while the temperature is adapted." },
    { key: "temperature", title: "Temperature", note: "What randomness is worth, in reward.", log: true },
    { key: "value", title: "Expected reward", note: "What the critics think of the flights they are shown, per second. 1 is a perfect flight." },
  ],
  es: [
    { key: "best_reward", title: "Best candidate", note: "Reward of the best one of each generation. It was partly lucky." },
    { key: "sigma", title: "Search radius", note: "Shrinks when the search closes in. If it grows without end, nothing it tries makes a difference.", log: true },
  ],
  imitation: [
    { key: "loss", title: "Distance to the expert", note: "Mean squared difference between what the network did and what the expert would have done.", log: true },
    { key: "expert_fraction", title: "Flown by the expert", note: "Share of the rockets. The network has to manage alone in the second half." },
  ],
};

/** Curves of an algorithm that has reported them. */
export const innerPlansFor = (algorithm: AlgorithmSpec["type"] | undefined, table: MetricsTable): InnerPlan[] => (algorithm ? INNER[algorithm].filter(({ key }) => table.keys.includes(key)) : []);
