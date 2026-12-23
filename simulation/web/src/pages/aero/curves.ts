import type { AeroSample, Analysis } from "../../api/types";
import type { LineSeries } from "../../charts";
import type { UnitMeta } from "../../lib/units";

/** What the coefficient charts show, worked out from the vehicle and the samples. Angles in samples are rad, on the page degrees. */

export const DEG = 180 / Math.PI;

const SOUND = 340.3; // m/s at sea level
const GRAVITY = 9.81;

/** Choices for the end of each axis. */
export const MACH_ENDS = [0.3, 0.6, 1, 1.5, 2, 3, 5];
export const ALPHA_ENDS = [20, 45, 90, 180];

/** Mach number a vehicle gets close to: the speed its motors give it without drag. */
export function topMach({ mass, motors }: Pick<Analysis, "mass" | "motors">): number {
  const impulse = motors.reduce((sum, m) => sum + m.count * m.impulse, 0);
  const burn = Math.max(0, ...motors.map((m) => m.burn_time));
  const speed = impulse / (mass.total - mass.propellant / 2) - GRAVITY * burn;
  return Math.max(0.05, Math.round((20 * speed) / SOUND) / 20);
}

/** The first choice that leaves some room beyond `value`, or the last one. */
export const endFor = (choices: readonly number[], value: number): number => choices.find((c) => c >= 1.15 * value) ?? choices.at(-1)!;

/** Distinct values in ascending order, without the noise of a conversion from degrees and back. */
export const distinct = (values: readonly number[], digits = 4): number[] => [...new Set(values.map((v) => Number(v.toFixed(digits))))].sort((a, b) => a - b);

/** An even grid that gives way to the sampled values, so that the curves have a value exactly where a sample is. */
export function sweep(start: number, end: number, count: number, samples: readonly number[]): number[] {
  const step = (end - start) / (count - 1);
  const inside = distinct(samples).filter((s) => s >= start && s <= end);
  const grid = Array.from({ length: count }, (_, i) => Number((start + i * step).toFixed(5))).filter((g) => inside.every((s) => Math.abs(s - g) > 0.3 * step));
  return [...grid, ...inside].sort((a, b) => a - b);
}

/** Where a click puts the cursor: on a sample that is close by, or else on a step people think in. */
export function snap(x: number, step: number, samples: readonly number[], end: number): number {
  const [near] = samples.toSorted((a, b) => Math.abs(a - x) - Math.abs(b - x));
  return near !== undefined && Math.abs(near - x) < 0.015 * end ? near : Number((Math.round(x / step) * step).toFixed(4));
}

/** Value of a curve between its points; null outside it and next to a gap. */
export function readCurve(x: readonly number[], y: readonly (number | null)[], at: number): number | null {
  const i = x.findIndex((v) => v >= at);
  if (i < 0) return null;
  const [a, b] = [y[Math.max(0, i - 1)], y[i]];
  if (x[i] === at || i === 0) return i === 0 && x[0]! > at ? null : (b ?? null);
  if (a == null || b == null) return null;
  return a + ((b - a) * (at - x[i - 1]!)) / (x[i]! - x[i - 1]!);
}

// --- samples ---------------------------------------------------------------------------------

export type Quantity = "ca" | "cn" | "cn_alpha" | "cp";

const SAME_ANGLE = 0.25; // deg
const SAME_MACH = 0.005;
/** Up to here, deg, the axial force stays within a percent of that at zero incidence, so any small angle will do. */
const STRAIGHT = 5;

/** Samples to compare with a curve against Mach number at this angle, one per Mach number and roll angle. */
export function samplesAtAngle(samples: readonly AeroSample[], alphaDeg: number, quantity: Quantity): AeroSample[] {
  const away = (s: AeroSample) => Math.abs(s.alpha * DEG - alphaDeg);
  const anySmall = quantity === "ca" && alphaDeg <= STRAIGHT;
  const nearest = new Map<string, AeroSample>();
  for (const s of samples) {
    const fits = anySmall ? s.alpha * DEG <= STRAIGHT + SAME_ANGLE : away(s) <= SAME_ANGLE;
    if (!fits || s[quantity] === null) continue;
    const key = `${s.mach.toFixed(3)}|${s.phi.toFixed(3)}|${s.power_on}`;
    const other = nearest.get(key);
    if (!other || away(s) < away(other)) nearest.set(key, s);
  }
  return [...nearest.values()];
}

/** Samples to compare with a curve against the angle of attack at this Mach number. */
export const samplesAtMach = (samples: readonly AeroSample[], mach: number, quantity: Quantity): AeroSample[] =>
  samples.filter((s) => s[quantity] !== null && Math.abs(s.mach - mach) <= SAME_MACH);

/** Samples of one origin, with the colour they have everywhere on the page. */
export interface Source {
  id: string;
  name: string;
  color: string;
  samples: readonly AeroSample[];
}

/** One set of points per source, roll angle and state of the motor. */
export function pointSeries(sources: readonly Source[], pick: (samples: readonly AeroSample[]) => AeroSample[], x: (s: AeroSample) => number, quantity: Quantity, unit: UnitMeta): LineSeries[] {
  return sources.flatMap(({ id, name, color, samples }) => {
    const groups = new Map<string, AeroSample[]>();
    for (const s of pick(samples)) {
      const group = `${s.power_on ? "on" : "off"}/${(s.phi * DEG).toFixed(0)}`;
      groups.set(group, [...(groups.get(group) ?? []), s]);
    }
    return [...groups].map(([group, members]): LineSeries => {
      const sorted = members.toSorted((a, b) => x(a) - x(b));
      const [first] = sorted;
      const label = [name, groups.size > 1 && `roll ${(first!.phi * DEG).toFixed(0)}°`, first!.power_on && "motor burning"].filter(Boolean).join(", ");
      return { id: `${id}/${group}`, label, unnamed: true, kind: "points", color, unit, x: sorted.map((s) => Number(x(s).toFixed(4))), y: sorted.map((s) => s[quantity]) };
    });
  });
}
