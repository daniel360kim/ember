import type { TuneSpec } from "../../../api/specs";
import type { ControllerSpec, JsonSchema, ParameterInfo } from "../../../api/types";
import { controllerText } from "../../../domain/controllers";
import { modelShape } from "../../../form/schema";
import { formatNumber } from "../../../lib/format";
import type { UnitMeta } from "../../../lib/units";
import type { Range } from "../../../ui/number";
import { dispersionsOf, environmentOf, type Conditions } from "../conditions";
import type { Design } from "../page";

/** A search of gains: what it is asked for, and what it found. */

/** What a search may change, by type of controller; mirrors MAIN_GAINS in control/tune.py. The others have nothing to tune. */
export const TUNED: Partial<Record<ControllerSpec["type"], readonly string[]>> = {
  pid: ["kp", "ki", "kd"], firmware: ["kp", "ki", "kd"], lqr: ["rate_max_deg_s", "integral_max_deg_s", "gimbal_max_deg"], indi: ["attitude_bandwidth", "rate_bandwidth", "filter_hz"], mpc: ["rate_max_deg_s", "gimbal_max_deg"],
};

/** The factor by which a gain may rise or fall unless somebody says otherwise. */
const REACH = 8;

export interface Bound {
  on: boolean;
  low: number;
  high: number;
}

export interface TuneSettings {
  /** Ranges that somebody has set, by field; the others follow the present gains. */
  bounds: Record<string, Bound>;
  method: TuneSpec["method"];
  /** 0: the average flight counts, 1: the worst ones. */
  robustness: number;
  flights: number;
  iterations: number;
  name: string;
}

export const FIRST_TUNING: TuneSettings = { bounds: {}, method: "cma", robustness: 0.5, flights: 32, iterations: 20, name: "" };

/** Candidates that fly at the same time; mirrors control/tune.py. */
export const CANDIDATES = 16;

export interface TunedField extends Bound {
  name: string;
  value: number;
  meta: UnitMeta;
  range: Range;
}

/** Every gain a search can change, with its range. One that is zero has been switched off and stays so. */
export function tunedFields(schema: JsonSchema, model: string, controller: ControllerSpec, bounds: Record<string, Bound>): TunedField[] {
  const shape = modelShape(schema, model);
  if (shape.kind !== "object") return [];
  return (TUNED[controller.type] ?? []).flatMap((name): TunedField[] => {
    const field = shape.fields.find((f) => f.name === name);
    const value = (controller as unknown as Record<string, unknown>)[name];
    if (field?.shape.kind !== "number" || typeof value !== "number") return [];
    const { range, meta } = field.shape;
    const digits = (v: number) => Number(v.toPrecision(2));
    const usual = { on: value > 0, low: Math.max(digits(value / REACH), range.min ?? 0), high: Math.min(digits(value * REACH), range.max ?? Infinity) };
    return [{ name, value, meta, range, ...usual, ...bounds[name] }];
  });
}

/** Why a search cannot start. */
export function tuningProblem(fields: readonly TunedField[], settings: TuneSettings, controller: ControllerSpec): string | null {
  if (!TUNED[controller.type]) return controller.type === "policy" ? "A policy has no gains; train it further instead" : "This controller has no gains to search";
  const chosen = fields.filter((f) => f.on);
  if (chosen.length === 0) return "Choose at least one gain to search";
  const empty = chosen.find((f) => !(f.low < f.high));
  if (empty) return "The lower limit of a range has to be below the upper one";
  if (settings.method === "gradient" && controller.type !== "pid") return "Only a PID can be tuned by gradients";
  return null;
}

/** `schema`: of a tuning. */
export function tuneConfig(settings: TuneSettings, fields: readonly TunedField[], design: Design, conditions: Conditions, schema: JsonSchema, parameters: readonly ParameterInfo[]): Omit<TuneSpec, "vehicle" | "guidance"> {
  const { method, robustness, flights, iterations, name } = settings;
  return {
    name: name.trim() || suggestedName(design), environment: environmentOf(conditions, schema), controller: design.controller, estimator: design.estimator, method, robustness, flights, iterations, seed: 0,
    bounds: Object.fromEntries(fields.filter((f) => f.on).map((f): [string, [number, number]] => [f.name, [f.low, f.high]])),
    dispersions: dispersionsOf(conditions, design, parameters),
  };
}

export const suggestedName = ({ controller }: Design): string => `Search from ${controllerText(controller)}`;

// --- what it found ----------------------------------------------------------------------------------------

type When = "before" | "after";

/** Summary of a finished search; see control/tune.py. */
export interface TuneSummary {
  controller: ControllerSpec;
  gains: Record<string, { before: number; after: number; low: number; high: number }>;
  objective: Partial<Record<When, number>>;
  contenders: Partial<Record<When, Record<string, number | null>>>;
  margins: Record<When, Record<string, number | null>>;
}

export const tuneSummary = (summary: Record<string, unknown>): TuneSummary | null => (summary.controller && summary.gains ? (summary as unknown as TuneSummary) : null);

/** "Kp 0.47, Ki 0.15, Kd 0.12" */
export const gainsText = (gains: TuneSummary["gains"], label: (field: string) => string): string => Object.entries(gains).map(([field, { after }]) => `${label(field)} ${formatNumber(after, 2)}`).join(", ");

/** One number before and after a search. */
export interface Row {
  id: string;
  label: string;
  hint: string;
  unit: UnitMeta;
  before: number | null;
  after: number | null;
  /** 1 if more is better, -1 if less is. */
  better: 1 | -1;
}

const DEGREES: UnitMeta = { unit: "deg" };
const PERCENT: UnitMeta = { unit: "", display_unit: "%", display_scale: 100 };

const FLOWN: Omit<Row, "before" | "after">[] = [
  { id: "success_rate", label: "Held until burnout", unit: PERCENT, better: 1, hint: "Share of the 200 flights of the final test in which the rocket did not turn over" },
  { id: "tilt_rms_deg", label: "RMS tilt, usual flight", unit: DEGREES, better: -1, hint: "Half of the flights had less" },
  { id: "tilt_rms_p95_deg", label: "RMS tilt, bad flight", unit: DEGREES, better: -1, hint: "One flight in twenty had more" },
  { id: "gimbal_speed_deg_s", label: "Work of the servos", unit: { unit: "deg/s" }, better: -1, hint: "Mean speed of the nozzle in the usual flight. Less saves battery and gears." },
];

const MARGIN_ROWS: Omit<Row, "before" | "after">[] = [
  { id: "stable_share", label: "Burn with a stable loop", unit: PERCENT, better: 1, hint: "Share of the burn in which the loop of the nominal rocket is stable" },
  { id: "gain_margin_db", label: "Least gain up", unit: { unit: "dB" }, better: 1, hint: "Smallest margin over the burn while the loop is stable" },
  { id: "gain_reduction_db", label: "Least gain down", unit: { unit: "dB" }, better: 1, hint: "Smallest margin over the burn while the loop is stable" },
  { id: "phase_margin_deg", label: "Least phase margin", unit: DEGREES, better: 1, hint: "Smallest margin over the burn while the loop is stable" },
];

export function comparisonRows({ contenders, margins }: TuneSummary): { flown: Row[]; margins: Row[] } {
  const rows = (list: Omit<Row, "before" | "after">[], from: Partial<Record<When, Record<string, number | null>>>) => list.map((row) => ({ ...row, before: from.before?.[row.id] ?? null, after: from.after?.[row.id] ?? null }));
  return { flown: contenders.before ? rows(FLOWN, contenders) : [], margins: rows(MARGIN_ROWS, margins) };
}

/** What a search came to, in a sentence. */
export function outcomeText({ gains, contenders: { before, after }, margins }: TuneSummary): { better: boolean; text: string } {
  const same = Object.values(gains).every((g) => g.before === g.after);
  if (same) return { better: false, text: "The search found nothing better than the gains it started from." };
  if (!before || !after) return { better: true, text: "The search was stopped before its result was tested." };
  const [held, was] = [after.success_rate ?? 0, before.success_rate ?? 0];
  const [tilt, tilted] = [after.tilt_rms_deg ?? NaN, before.tilt_rms_deg ?? NaN];
  const percent = (share: number) => `${formatNumber(100 * share, 3)} %`;
  const flights = held === was ? `Both hold ${percent(held)} of the flights` : `The new gains hold ${percent(held)} of the flights, the old ones ${percent(was)}`;
  const better = held > was || (held === was && tilt < tilted);
  // The search looks at flights only, so it may well trade away a margin that people care about.
  const [firm, firmer] = [margins.after.stable_share ?? 1, margins.before.stable_share ?? 1];
  const loop = firm < firmer ? ` For the nominal rocket, though, the loop is stable over less of the burn: ${percent(firm)} against ${percent(firmer)}.` : "";
  return { better, text: `${flights}, with a usual tilt of ${formatNumber(tilt, 2)}° against ${formatNumber(tilted, 2)}°.${loop}` };
}

/** Gains that would perhaps have gone further; mirrors Tuned.at_the_edge. */
export const atTheEdge = (gains: TuneSummary["gains"]): string[] =>
  Object.entries(gains).filter(([, { after, low, high }]) => {
    const place = low > 0 ? Math.log(after / low) / Math.log(high / low) : (after - low) / (high - low);
    return place < 0.02 || place > 0.98;
  }).map(([name]) => name);
