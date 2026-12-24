import { percentile } from "../../../lib/sample";
import { readChannel, type Crowd } from "./crowd";

/** How a recorded quantity is spread over the rockets that fly, at every instant of the common clock. */
export interface Bands {
  time: Float64Array;
  low: Float64Array;
  middle: Float64Array;
  high: Float64Array;
}

const INSTANTS = 90;

/** Median and the middle nine tenths. Rockets count from when they join until they are lost or done. */
export function bandsOf(crowd: Crowd, values: ArrayLike<number>): Bands {
  const time = Float64Array.from({ length: INSTANTS }, (_, i) => (crowd.duration * i) / (INSTANTS - 1));
  const [low, middle, high] = [5, 50, 95].map(() => new Float64Array(INSTANTS).fill(NaN)) as [Float64Array, Float64Array, Float64Array];
  const known = new Float64Array(crowd.count);
  time.forEach((t, i) => {
    let flying = 0;
    for (let n = 0; n < crowd.count; n++) {
      const value = readChannel(crowd, values, n, t);
      if (Number.isFinite(value)) known[flying++] = value;
    }
    if (flying === 0) return;
    const sorted = known.subarray(0, flying).sort();
    [low[i], middle[i], high[i]] = [percentile(sorted, 5), percentile(sorted, 50), percentile(sorted, 95)];
  });
  return { time, low, middle, high };
}

/** Share of the rockets that have joined by then and are not lost, 0 to 1. */
export function survivors({ count, start, end, duration, snapshot }: Crowd): { time: Float64Array; share: Float64Array } {
  const time = Float64Array.from({ length: INSTANTS }, (_, i) => (duration * i) / (INSTANTS - 1));
  const share = time.map((t) => {
    let [joined, lost] = [0, 0];
    for (let n = 0; n < count; n++) {
      if (start[n]! <= t) joined++;
      if (snapshot.outcome[n] === 0 && end[n]! <= t) lost++;
    }
    return joined > 0 ? 1 - lost / joined : 1;
  });
  return { time, share };
}

/** History of one rocket on the common clock. */
export function historyOf({ snapshot, count, start, last }: Crowd, values: ArrayLike<number>, n: number): { x: number[]; y: number[] } {
  const samples = Array.from({ length: last[n]! + 1 }, (_, k) => k);
  return { x: samples.map((k) => start[n]! + snapshot.time[k]!), y: samples.map((k) => values[k * count + n]!) };
}

/** Angle between the nozzle and the axis of the rocket, for every sample of every rocket, rad. */
export function nozzleAngles({ snapshot: { gimbal } }: Crowd): Float32Array {
  return Float32Array.from({ length: gimbal.length / 2 }, (_, i) => Math.hypot(gimbal[2 * i]!, gimbal[2 * i + 1]!));
}

export interface RocketRow {
  n: number;
  /** As the simulator numbers it: 0 lost, 1 held, 2 out of time. */
  outcome: number;
  start: number;
  end: number;
  /** rad; NaN when it was not recorded. */
  largestTilt: number;
}

/** Every rocket of the crowd, the lost ones first and those among them first that were lost first. */
export function rowsOf(crowd: Crowd): RocketRow[] {
  const { snapshot, count, start, end, last } = crowd;
  const tilt = snapshot.channels.tilt;
  const rows = Array.from({ length: count }, (_, n): RocketRow => {
    let largest = tilt ? 0 : NaN;
    if (tilt) for (let k = 0; k <= last[n]!; k++) largest = Math.max(largest, tilt[k * count + n]!);
    return { n, outcome: snapshot.outcome[n]!, start: start[n]!, end: end[n]!, largestTilt: largest };
  });
  const lost = rows.filter((r) => r.outcome === 0).sort((a, b) => a.end - b.end);
  return [...lost, ...rows.filter((r) => r.outcome !== 0).sort((a, b) => b.largestTilt - a.largestTilt)];
}
