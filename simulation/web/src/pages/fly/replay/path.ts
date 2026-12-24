import { interpolate, locate } from "../../../lib/sample";
import type { Vec3 } from "../../../scene";
import type { Flight } from "../../../state/flights";

export const positionAt = (flight: Flight, time: number): Vec3 => interpolate(flight.channel("position")!.data, 3, locate(flight.time, time)) as Vec3;

/** Extent of the flown path and the pad, m. */
export function extentOf(flight: Flight): { min: Vec3; max: Vec3 } {
  const min: Vec3 = [0, 0, 0];
  const max: Vec3 = [0, 0, 0];
  const { data } = flight.channel("position")!;
  for (let i = 0; i < data.length; i++) {
    min[i % 3] = Math.min(min[i % 3]!, data[i]!);
    max[i % 3] = Math.max(max[i % 3]!, data[i]!);
  }
  return { min, max };
}

export interface WindSample {
  /** On the path. */
  at: Vec3;
  /** Mean velocity of the air around there, m/s. */
  wind: Vec3;
}

/** The wind met on the way up at `count` heights, each averaged over its share of the climb so that gusts do not decide. */
export function windOnTheWay(flight: Flight, apogee: number | null, count = 6): WindSample[] {
  const position = flight.channel("position");
  const wind = flight.channel("wind");
  if (!position || !wind) return [];
  const last = apogee === null ? flight.time.length - 1 : locate(flight.time, apogee).index;
  const top = position.data[3 * last + 2]!;
  const samples: WindSample[] = [];
  for (let k = 0; k < count; k++) {
    const [low, high] = [(k / count) * top, ((k + 1) / count) * top];
    const sum = [0, 0, 0];
    let n = 0;
    let nearest = { index: 0, away: Infinity };
    for (let i = 0; i <= last; i++) {
      const z = position.data[3 * i + 2]!;
      if (z < low || z > high) continue;
      n++;
      for (let c = 0; c < 3; c++) sum[c]! += wind.data[3 * i + c]!;
      const away = Math.abs(z - (low + high) / 2);
      if (away < nearest.away) nearest = { index: i, away };
    }
    if (n === 0) continue;
    const at = [0, 1, 2].map((c) => position.data[3 * nearest.index + c]!) as Vec3;
    samples.push({ at, wind: sum.map((s) => s / n) as Vec3 });
  }
  return samples;
}

/** Compass direction from which the path is seen from the side, deg: across the line from the pad to the landing point. */
export function sideOf(flight: Flight): number {
  const { data } = flight.channel("position")!;
  const [east, north] = [data[data.length - 3]!, data[data.length - 2]!];
  if (Math.hypot(east, north) < 5) return 150;
  const towards = (Math.atan2(east, north) * 180) / Math.PI;
  // Of the two sides the southern one, where the sun is and where maps are read from.
  const side = [towards + 90, towards - 90].sort((a, b) => Math.cos((a * Math.PI) / 180) - Math.cos((b * Math.PI) / 180))[0]!;
  return (side + 360) % 360;
}
