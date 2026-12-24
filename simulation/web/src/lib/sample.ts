/** Sampling of time histories. Times are ascending and may repeat (one sample either side of an event). */

export interface Location {
  /** Index of the sample at or before the time. */
  index: number;
  /** How far towards the next sample, 0 to 1. */
  fraction: number;
}

export function locate(time: ArrayLike<number>, t: number): Location {
  const n = time.length;
  if (n === 0 || t <= time[0]!) return { index: 0, fraction: 0 };
  if (t >= time[n - 1]!) return { index: n - 1, fraction: 0 };
  let low = 0;
  let high = n - 1;
  while (high - low > 1) {
    const mid = (low + high) >> 1;
    if (time[mid]! <= t) low = mid;
    else high = mid;
  }
  const span = time[high]! - time[low]!;
  return { index: low, fraction: span > 0 ? (t - time[low]!) / span : 0 };
}

/** Row `at` of a table with `size` values per row, linearly interpolated. */
export function interpolate(data: ArrayLike<number>, size: number, at: Location): number[] {
  const a = at.index * size;
  const b = Math.min(a + size, data.length - size);
  const row = new Array<number>(size);
  for (let i = 0; i < size; i++) row[i] = data[a + i]! + (data[b + i]! - data[a + i]!) * at.fraction;
  return row;
}

/** Interpolated unit quaternion; the sign of either end does not matter. */
export function interpolateQuaternion(data: ArrayLike<number>, at: Location): [number, number, number, number] {
  const a = at.index * 4;
  const b = Math.min(a + 4, data.length - 4);
  let dot = 0;
  for (let i = 0; i < 4; i++) dot += data[a + i]! * data[b + i]!;
  const sign = dot < 0 ? -1 : 1;
  const q = [0, 1, 2, 3].map((i) => data[a + i]! * (1 - at.fraction) + sign * data[b + i]! * at.fraction);
  const norm = Math.hypot(...q) || 1;
  return [q[0]! / norm, q[1]! / norm, q[2]! / norm, q[3]! / norm];
}

/** One column of a table with `size` values per row. */
export function column(data: ArrayLike<number>, size: number, index: number): Float32Array {
  const out = new Float32Array(data.length / size);
  for (let i = 0; i < out.length; i++) out[i] = data[i * size + index]!;
  return out;
}

/** Percentile `p`, 0 to 100, of ascending values: linear between the ranks, like numpy. */
export function percentile(sorted: ArrayLike<number>, p: number): number {
  const at = (p / 100) * (sorted.length - 1);
  const i = Math.floor(at);
  return sorted[i]! + (at - i) * ((sorted[i + 1] ?? sorted[i]!) - sorted[i]!);
}
