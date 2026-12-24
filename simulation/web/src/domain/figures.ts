import { fieldLabel, formatNumber, formatQuantity, humanize, NO_VALUE, quantity } from "../lib/format";
import type { UnitMeta } from "../lib/units";

/** Names and units of the numbers a run reports, in its summary and in its metrics. */
interface Figure {
  label: string;
  meta: UnitMeta;
}

const PLAIN: UnitMeta = {};
const DEGREES: UnitMeta = { unit: "rad", display_unit: "deg", display_scale: 180 / Math.PI };
const PERCENT: UnitMeta = { unit: "", display_unit: "%", display_scale: 100 };
const UNITS: Record<string, UnitMeta> = {
  apogee: { unit: "m" }, apogee_time: { unit: "s" }, flight_time: { unit: "s" }, burnout_time: { unit: "s" }, burnout_altitude: { unit: "m" },
  max_speed: { unit: "m/s" }, max_acceleration: { unit: "m/s^2" }, rail_exit_speed: { unit: "m/s" }, landing_speed: { unit: "m/s" }, drift: { unit: "m" },
  landing_east: { unit: "m" }, landing_north: { unit: "m" }, min_stability: { unit: "cal" }, max_stability: { unit: "cal" },
  deployment_speed: { unit: "m/s" }, deployment_delay: { unit: "s" },
  learning_rate: PLAIN, // not a percentage, unlike other rates
  max_dynamic_pressure: { unit: "Pa" }, max_tilt: DEGREES, max_alpha: DEGREES, cp: { unit: "m" }, mass: { unit: "kg" }, seconds: { unit: "s" }, wall_time: { unit: "s" },
};
const SUFFIXES: [RegExp, UnitMeta][] = [[/_deg$|^eval_tilt_/, { unit: "deg" }], [/_deg_s$/, { unit: "deg/s" }], [/_(rate|fraction)$/, PERCENT], [/_seconds$/, { unit: "s" }]];

/** What "Max tilt" is, wherever it is shown; `max_tilt` in ember_sim.sim.statistics. */
export const MAX_TILT = "Largest angle between its long axis and the vertical, from leaving the rail, rod or pad to burnout";

/** Names that the key does not spell out. */
const LABELS: Record<string, string> = {
  ca: "Axial force", cn: "Normal force", cm: "Pitching moment", deployment_speed: "Opening speed", deployment_delay: "Opens after apogee", landed_rate: "Lands safely", success_rate: "Reaches the goal", eval_success_rate: "Evaluation: reaches the goal", eval_tilt_mean: "Evaluation: mean of the largest tilts", eval_tilt_p95: "Evaluation: tilt of 19 in 20", eval_tilt_final: "Evaluation: tilt at the end",
};

export function figureOf(key: string): Figure {
  const meta = UNITS[key] ?? SUFFIXES.find(([suffix]) => suffix.test(key))?.[1] ?? PLAIN;
  return { label: LABELS[key] ?? fieldLabel(key, meta.unit), meta };
}

/** Any summary value as short text. */
export function formatFigure(key: string, value: unknown): string {
  if (typeof value === "number") return formatQuantity(value, figureOf(key).meta);
  if (typeof value === "boolean") return value ? "Yes" : "No";
  if (typeof value === "string") return humanize(value);
  if (Array.isArray(value) && value.every((v) => typeof v === "number")) return value.map((v) => formatNumber(v)).join(", ");
  return NO_VALUE;
}

/** What stands next to a median, wherever one is shown. */
export const MEDIAN = "Median of all flights, and the range that holds nine out of ten.";

/** A number that a run has come to, for people. */
export interface Result {
  key: string;
  label: string;
  text: string;
  /** Of a batch, for which the median stands: where nine out of ten flights lie. Not there if both ends read the same. */
  range?: string;
}

/** Everything in the summary of a run that can be shown as a single figure. */
export function resultsOf(summary: Record<string, unknown>): Result[] {
  const spread = (summary.spread ?? {}) as Record<string, Record<"p5" | "p50" | "p95", number>>;
  // Older batches also have the numbers and the outcome of their nominal flight here, and count flights that never landed as a success.
  const single = figuresIn(summary).filter((key) => !(key in spread) && !(summary.spread && ["outcome", "success_rate"].includes(key)));
  return [
    ...single.map((key) => ({ key, label: figureOf(key).label, text: formatFigure(key, summary[key]) })),
    ...Object.entries(spread).map(([key, { p5, p50, p95 }]) => {
      const { label, meta } = figureOf(key);
      const [low, high] = [quantity(p5, meta, 3).value, quantity(p95, meta, 3).value];
      return { key, label, text: formatQuantity(p50, meta), ...(low !== high && { range: `${low} to ${formatQuantity(p95, meta, 3)}` }) };
    }),
  ];
}

/** The entries of a summary that can be shown as a single figure. */
export function figuresIn(summary: Record<string, unknown>): string[] {
  return Object.keys(summary).filter((key) => ["number", "string", "boolean"].includes(typeof summary[key]));
}
