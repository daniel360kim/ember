import type { Dispersion } from "../../../api/specs";
import type { FlightRow, Influence, LandingPattern, Outcome, ParameterInfo } from "../../../api/types";
import { figureOf } from "../../../domain/figures";
import { parameterLabel, parameterUnit } from "../../../domain/parameters";
import { formatNumber } from "../../../lib/format";
import { displayUnit, unitLabel } from "../../../lib/units";
import type { Tone } from "../../../ui";

/** What a batch of flights amounts to. */

export const OUTCOMES: Record<Outcome, { label: string; tone: Tone }> = {
  landed: { label: "Landed", tone: "ok" }, ballistic: { label: "No parachute", tone: "danger" }, lost_control: { label: "Lost control", tone: "danger" }, no_liftoff: { label: "No liftoff", tone: "danger" },
  timeout: { label: "Still in the air", tone: "warn" }, ended: { label: "Ended early", tone: "neutral" }, failed: { label: "Not computed", tone: "danger" },
};

/** Mirrors SUCCESSFUL in ember_sim.sim.statistics. */
export const isSuccess = (outcome: Outcome): boolean => outcome === "landed" || outcome === "ended";

export interface BatchFlight {
  /** 0 is the nominal one. */
  n: number;
  row: FlightRow;
  /** It has a time history to replay. */
  saved: boolean;
}

/** A headline number of a flight; NaN for what did not happen. */
export const numberOf = ({ row }: BatchFlight, name: string): number => (typeof row[name] === "number" ? row[name] : NaN);

/** Those that went wrong come first, otherwise as they were flown. */
export function failuresFirst(rows: readonly FlightRow[], saved: readonly number[]): BatchFlight[] {
  const kept = new Set(saved);
  const flights = rows.map((row, n): BatchFlight => ({ n, row, saved: kept.has(n) }));
  return [...flights.filter((f) => !isSuccess(f.row.outcome)), ...flights.filter((f) => isSuccess(f.row.outcome))];
}

// --- bands over time ----------------------------------------------------------------------------------

const PERCENTILES = [5, 50, 95] as const;

export interface Bands {
  /** The first flight. */
  nominal: Float32Array;
  low: Float64Array;
  middle: Float64Array;
  high: Float64Array;
  /** Flights they are made of. */
  count: number;
}

/**
 * Percentiles at every instant, from values as [flight][time] with NaN where a flight had ended.
 * After the first ones only flights that failed may have been saved. To count these alone would be
 * wrong, so only the unbroken row at the beginning is used.
 */
export function bandsOf(values: ArrayLike<number>, flights: readonly number[], instants: number): Bands {
  const count = Math.max(0, flights.findIndex((n, i) => n !== i) < 0 ? flights.length : flights.findIndex((n, i) => n !== i));
  const [low, middle, high] = PERCENTILES.map(() => new Float64Array(instants).fill(NaN)) as [Float64Array, Float64Array, Float64Array];
  for (let t = 0; t < instants; t++) {
    const known: number[] = [];
    for (let k = 0; k < count; k++) if (Number.isFinite(values[k * instants + t]!)) known.push(values[k * instants + t]!);
    if (known.length === 0) continue;
    known.sort((a, b) => a - b);
    [low, middle, high].forEach((band, i) => (band[t] = percentile(known, PERCENTILES[i]!)));
  }
  return { nominal: Float32Array.from({ length: instants }, (_, t) => values[t] ?? NaN), low, middle, high, count };
}

/** Linear between the ranks, like numpy. */
export function percentile(sorted: readonly number[], p: number): number {
  const at = (p / 100) * (sorted.length - 1);
  const i = Math.floor(at);
  return sorted[i]! + (at - i) * ((sorted[i + 1] ?? sorted[i]!) - sorted[i]!);
}

// --- where they come down --------------------------------------------------------------------------------

/** Outline of a landing ellipse, m east and north of the pad. */
export function ellipseOutline({ semi_major: a, semi_minor: b, azimuth_deg: azimuth }: LandingPattern["ellipses"][number], [east, north]: readonly [number, number], points = 72): [number, number][] {
  const turn = (azimuth * Math.PI) / 180;
  return Array.from({ length: points }, (_, i) => {
    const angle = (2 * Math.PI * i) / points;
    const [along, across] = [a * Math.cos(angle), b * Math.sin(angle)];
    return [east + along * Math.sin(turn) + across * Math.cos(turn), north + along * Math.cos(turn) - across * Math.sin(turn)];
  });
}

/** Round distances from the pad, three or so of them up to `reach`, m. */
export function ringsFor(reach: number): number[] {
  const step = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000].find((s) => reach / s <= 4.5) ?? 10_000;
  return Array.from({ length: Math.floor(reach / step) }, (_, i) => (i + 1) * step);
}

// --- what matters -------------------------------------------------------------------------------------------

const AXES: Record<string, readonly string[]> = { wind_offset: ["east", "north", "up"] };

/** "Extra wind, east": a parameter, or one component of it. */
export function parameterName(parameter: string, component: Influence["component"]): string {
  const name = parameterLabel(parameter);
  if (component === null) return name;
  return `${name}, ${component === "magnitude" ? "size" : ((AXES[parameter] ?? ["x", "y", "z"])[component] ?? component + 1)}`;
}

/** What influences can be asked about, the most telling first. */
export function questionsOf(influences: Record<string, Influence[]>): { value: string; label: string }[] {
  const order = ["success", "max_tilt", "apogee", "landing_speed", "drift", "max_speed", "rail_exit_speed"];
  const rank = (name: string) => (order.indexOf(name) + order.length + 1) % (order.length + 1);
  return Object.keys(influences).sort((a, b) => rank(a) - rank(b)).map((value) => ({ value, label: value === "success" ? "Landing safely" : figureOf(value).label }));
}

/** A parameter of one flight, and where in the range of the batch it lies. */
export interface Deviation {
  name: string;
  text: string;
  /** -1 at the lower limit, 1 at the upper one. */
  position: number;
}

/** What was furthest from the middle about a flight, the most unusual first. */
export function deviationsOf(parameters: Record<string, unknown>, known: readonly ParameterInfo[], spread: Record<string, Dispersion>): Deviation[] {
  return known.flatMap((info): Deviation[] => {
    const value = parameters[info.name];
    const limits = spread[info.name];
    // The seed of the gusts names a pattern. Its value means nothing.
    if (value === undefined || !limits || limits.distribution === "fixed" || info.name === "gust_seed") return [];
    const { unit, scale } = displayUnit(parameterUnit(info));
    const values = [value].flat() as number[];
    const limit = (which: "low" | "high", i: number) => ([limits[which] ?? 0].flat() as number[]).at(Math.min(i, [limits[which]].flat().length - 1))!;
    return values
      .map((v, i): Deviation => {
        const [low, high] = [limit("low", i), limit("high", i)];
        const label = unitLabel(unit);
        const text = `${formatNumber(v * scale, 3)}${label === "×" || label === "°" || !label ? label : ` ${label}`}`;
        return { name: parameterName(info.name, values.length > 1 ? i : null), text, position: high > low ? (2 * (v - low)) / (high - low) - 1 : 0 };
      })
      .sort((a, b) => Math.abs(b.position) - Math.abs(a.position))
      .slice(0, 1);
  }).sort((a, b) => Math.abs(b.position) - Math.abs(a.position));
}
