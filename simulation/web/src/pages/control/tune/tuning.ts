import type { TuneSpec, VehicleSpec } from "../../../api/specs";
import type { ControllerSpec, JsonSchema } from "../../../api/types";
import { modelShape } from "../../../form/schema";
import { formatNumber } from "../../../lib/format";
import type { UnitMeta } from "../../../lib/units";
import type { Range } from "../../../ui/number";
import { angleOf } from "../compare/comparison";
import { ANGLES, heldText, judged, percent, SURE, type Against } from "../compare/ranking";
import { environmentOf, launchOf, type Conditions } from "../conditions";
import { designText } from "../design/kinds";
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

/** Candidates that fly at the same time in a search by evolution; mirrors control/tune.py. */
const CANDIDATES = 16;

/** Flights of a search, without those of its final test. */
export const burnsOf = ({ method, flights, iterations }: Pick<TuneSpec, "method" | "flights" | "iterations">): number => (method === "cma" ? CANDIDATES : 1) * flights * iterations;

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
export function tuneConfig(settings: TuneSettings, fields: readonly TunedField[], design: Design, conditions: Conditions, schema: JsonSchema): Omit<TuneSpec, "vehicle" | "guidance"> {
  const { method, robustness, flights, iterations, name } = settings;
  return {
    name: name.trim() || suggestedName(design), environment: environmentOf(conditions, schema), launch: launchOf(conditions, schema), controller: design.controller, estimator: design.estimator, method, robustness, flights, iterations, seed: 0,
    bounds: Object.fromEntries(fields.filter((f) => f.on).map((f): [string, [number, number]] => [f.name, [f.low, f.high]])),
    dispersions: conditions.dispersions,
  };
}

export const suggestedName = ({ controller }: Design): string => `Search from ${designText(controller)}`;

/** What a search was started with. */
export type TuneConfig = TuneSpec & { vehicle: VehicleSpec };

// --- what it found ----------------------------------------------------------------------------------------

type When = "before" | "after";

/** Summary of a finished search; see control/tune.py. */
export interface TuneSummary {
  controller: ControllerSpec;
  gains: Record<string, { before: number; after: number; low: number; high: number }>;
  objective: Partial<Record<When, number>>;
  /** Angle beyond which a rocket was not held any more. */
  held_within_deg: number;
  contenders: Partial<Record<When, Record<string, number | null>>>;
  margins: Record<When, Record<string, number | null>>;
}

/** The summary of a run of this kind; null while it is not over. Older ones do not say the angle, which was the usual one, and have another name for the share of flights held. */
export function tuneSummary(summary: Record<string, unknown>): TuneSummary | null {
  if (!summary.controller || !summary.gains) return null;
  const found = { held_within_deg: 45, ...summary } as unknown as TuneSummary;
  const contenders = Object.entries(found.contenders).map(([when, { success_rate, ...numbers }]) => [when, success_rate === undefined ? numbers : { held_rate: success_rate, ...numbers }]);
  return { ...found, contenders: Object.fromEntries(contenders) as TuneSummary["contenders"] };
}

/** "Kp 0.47, Ki 0.15, Kd 0.12" */
export const gainsText = (gains: TuneSummary["gains"], label: (field: string) => string): string => Object.entries(gains).map(([field, { after }]) => `${label(field)} ${formatNumber(after, 2)}`).join(", ");

/** Names of the contenders of the final test, in which the gains of the start and the ones found fly the same flights. */
export const OLD = "before";
export const NEW = "after";

/** One number before and after a search. */
export interface Row {
  id: string;
  label: string;
  hint: string;
  unit: UnitMeta;
  before: number | null;
  after: number | null;
  /** Null if the difference says nothing. */
  verdict: "better" | "worse" | "chance" | null;
}

type Kind = Omit<Row, "before" | "after" | "verdict"> & {
  /** 1 if more is better, -1 if less is. */
  better: 1 | -1;
};

const DEGREES: UnitMeta = { unit: "deg" };
const PERCENT: UnitMeta = { unit: "", display_unit: "%", display_scale: 100 };

const FLOWN: Kind[] = [
  { id: "held_rate", label: "Held", unit: PERCENT, better: 1, hint: "" },
  { id: "tilt_rms_deg", label: "RMS tilt, usual flight", unit: DEGREES, better: -1, hint: "Half of the flights had less" },
  { id: "tilt_rms_p95_deg", label: "RMS tilt, bad flight", unit: DEGREES, better: -1, hint: "One flight in twenty had more" },
  { id: "error_rms_deg", label: "RMS attitude error, usual flight", unit: DEGREES, better: -1, hint: "Of the angle between the nose and where the guidance wants it. Half of the flights had less" },
  { id: "error_rms_p95_deg", label: "RMS attitude error, bad flight", unit: DEGREES, better: -1, hint: "One flight in twenty had more" },
  { id: "gimbal_speed_deg_s", label: "Work of the servos", unit: { unit: "deg/s" }, better: -1, hint: "Mean speed of the nozzle in the usual flight. Less saves battery and gears." },
];

const MARGINS: Kind[] = [
  { id: "stable_share", label: "Loop is stable for", unit: PERCENT, better: 1, hint: "Share of the burn in which the loop of the nominal rocket is stable" },
  { id: "gain_margin_db", label: "Least gain up", unit: { unit: "dB" }, better: 1, hint: "Smallest margin over the burn while the loop is stable" },
  { id: "gain_reduction_db", label: "Least gain down", unit: { unit: "dB" }, better: 1, hint: "Smallest margin over the burn while the loop is stable" },
  { id: "phase_margin_deg", label: "Least phase margin", unit: DEGREES, better: 1, hint: "Smallest margin over the burn while the loop is stable" },
];

/** Differences below this share are not worth a word. */
const SLIGHT = 0.02;

/** The numbers of a search side by side. `versus`: the new gains against the old ones in the final test, once that is known. */
export function comparisonRows({ contenders, margins, held_within_deg: within }: TuneSummary, versus: Against | null): { flown: Row[]; margins: Row[] } {
  const rows = (kinds: Kind[], from: Partial<Record<When, Record<string, number | null>>>, isChance: (id: string) => boolean) =>
    kinds.map(({ better, ...kind }): Row => {
      const [before, after] = [from.before?.[kind.id] ?? null, from.after?.[kind.id] ?? null];
      const change = before === null || after === null ? 0 : (after - before) * better;
      const verdict = Math.abs(change) <= (kind.id === "held_rate" ? 0 : SLIGHT * Math.abs(before ?? 0)) ? null : isChance(kind.id) ? "chance" : change > 0 ? "better" : "worse";
      return { ...kind, before, after, verdict };
    });
  const { before } = contenders;
  const angle = angleOf(before ?? {});
  const held = { label: angle === "tilt" ? "Held upright" : "Held on course", hint: heldText(angle, within) };
  const flown = FLOWN.filter(({ id }) => before && id in before).map((kind) => (kind.id === "held_rate" ? { ...kind, ...held } : kind));
  return { flown: before ? rows(flown, contenders, (id) => versus !== null && byChance(versus, id)) : [], margins: rows(MARGINS, margins, () => false) };
}

/** Whether luck would do as an explanation: a test on the flights that only one held, or on those in which one was better than the other. */
function byChance(versus: Against, id: string): boolean {
  if (id === "held_rate") return versus.chance >= SURE;
  const difference = versus.difference(id);
  return difference !== null && Math.abs(difference.betterShare - 0.5) < 0.98 / Math.sqrt(versus.both);
}

/** What a search came to, in a few sentences. */
export function outcomeText({ gains, contenders: { before, after }, margins }: TuneSummary, versus: Against | null): { tone: "ok" | "warn" | "neutral"; title: string; text: string } {
  if (Object.values(gains).every((g) => g.before === g.after)) return { tone: "neutral", title: "The old gains stay", text: "The search found nothing better than the gains it started from." };
  if (!before || !after || !versus) return { tone: "neutral", title: "New gains, not tested", text: "The search was stopped before it could compare its result with the old gains." };
  const [holds, held] = [after.held_rate ?? 0, before.held_rate ?? 0];
  const flights = holds === held ? `Both hold ${percent(holds)} of the flights.` : `The new gains hold ${percent(holds)} of the flights, the old ones ${percent(held)}${versus.chance < SURE ? "" : ", which could be chance"}.`;
  const angle = versus.difference(`${versus.angle}_rms_deg`);
  const calm = !angle ? "" : ` Where both hold, the ${ANGLES[versus.angle]} is ${angle.low <= 0 && angle.high >= 0 ? "about the same" : `${formatNumber(Math.abs(angle.mean), 2)}° ${angle.mean < 0 ? "less" : "more"} on average with the new ones`}.`;
  // The search looks at flights only. A loop that is unstable for a moment may well hold them all, but people should know.
  const [now, then] = [margins.after, margins.before].map((m) => 1 - (m.stable_share ?? 1)) as [number, number];
  const loop = now > then ? ` The loop of the nominal rocket is unstable for longer, though: ${percent(now)} of the burn instead of ${percent(then)}.` : "";
  const verdict = judged(versus);
  const title = { better: "Better gains found", worse: "The old gains are better", equal: "New gains, about as good as the old ones" }[verdict];
  return { tone: verdict === "better" ? "ok" : verdict === "worse" ? "warn" : "neutral", title, text: flights + calm + loop };
}

/** Gains that would perhaps have gone further; mirrors Tuned.at_the_edge. */
export const atTheEdge = (gains: TuneSummary["gains"]): string[] =>
  Object.entries(gains).filter(([, { after, low, high }]) => {
    const place = low > 0 ? Math.log(after / low) / Math.log(high / low) : (after - low) / (high - low);
    return place < 0.02 || place > 0.98;
  }).map(([name]) => name);
