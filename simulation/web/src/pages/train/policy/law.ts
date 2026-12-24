import type { Policy } from "../../../domain/training";
import { formatNumber } from "../../../lib/format";
import { locate } from "../../../lib/sample";
import { blankState, stateAt, type Crowd } from "../gym/crowd";

/** What a controller does about a tilt, as a picture: nozzle angle over tilt and tilt rate. */

/** Of the body: which way the rocket leans in the picture. */
export type Side = 0 | 1;

export interface Law {
  /** Ascending, rad and rad/s. */
  tilt: ArrayLike<number>;
  rate: ArrayLike<number>;
  /** [rate][tilt], rad. Positive pushes back a positive tilt. */
  command: Float32Array;
}

/** The law at a time of the flight, between the moments for which the server has computed it. */
export function lawAt({ arrays }: Policy, side: Side, time: number): Law {
  const { tilt, rate, command, time: moments } = arrays as Record<"tilt" | "rate" | "command" | "time", Float32Array>;
  const size = tilt.length * rate.length;
  const { index, fraction } = locate(moments, time);
  const from = (2 * index + side) * size;
  const to = fraction > 0 ? from + 2 * size : from;
  return { tilt, rate, command: Float32Array.from({ length: size }, (_, i) => command[from + i]! + (command[to + i]! - command[from + i]!) * fraction) };
}

/** The same picture for the PID of the flight computer, which is the same on both sides and all the time. */
export const pidLaw = ({ arrays }: Policy): Law => ({ tilt: arrays.tilt!, rate: arrays.rate!, command: Float32Array.from(arrays.pid!) });

/** Command at any point of the picture; NaN outside. */
export function readLaw({ tilt, rate, command }: Law, theta: number, omega: number): number {
  const width = tilt.length;
  if (theta < tilt[0]! || theta > tilt[width - 1]! || omega < rate[0]! || omega > rate[rate.length - 1]!) return NaN;
  const [a, r] = [locate(tilt, theta), locate(rate, omega)];
  const at = (i: number, j: number) => command[Math.min(j, rate.length - 1) * width + Math.min(i, width - 1)]!;
  const low = at(a.index, r.index) * (1 - a.fraction) + at(a.index + 1, r.index) * a.fraction;
  const high = at(a.index, r.index + 1) * (1 - a.fraction) + at(a.index + 1, r.index + 1) * a.fraction;
  return low * (1 - r.fraction) + high * r.fraction;
}

/** Pieces of the line on which the command has a value, each as [tilt, rate, tilt, rate]. */
export function isoline({ tilt, rate, command }: Law, level: number): [number, number, number, number][] {
  const width = tilt.length;
  const pieces: [number, number, number, number][] = [];
  for (let j = 0; j + 1 < rate.length; j++) {
    for (let i = 0; i + 1 < width; i++) {
      const corners = [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]] as const;
      const values = corners.map(([a, b]) => command[b * width + a]! - level);
      const crossings: [number, number][] = [];
      for (let k = 0; k < 4; k++) {
        const [v, w] = [values[k]!, values[(k + 1) % 4]!];
        if (v > 0 === w > 0) continue;
        const [[a, b], [c, d]] = [corners[k]!, corners[(k + 1) % 4]!];
        const f = v / (v - w);
        crossings.push([tilt[a]! + (tilt[c]! - tilt[a]!) * f, rate[b]! + (rate[d]! - rate[b]!) * f]);
      }
      for (let k = 0; k + 1 < crossings.length; k += 2) pieces.push([...crossings[k]!, ...crossings[k + 1]!]);
    }
  }
  return pieces;
}

// --- gains ---------------------------------------------------------------------------------------------

export interface Gains {
  kp: number;
  kd: number;
  /** Tilt at which the nozzle is centred, rad; null if it never is. */
  centre: number | null;
}

/** What the law is like near upright at every moment, for one side. */
export const gainsOf = ({ header }: Policy, side: Side): Gains[] => header.gains.map((moment, i) => ({ kp: moment[side]![0], kd: moment[side]![1], centre: header.centre[i]![side]! }));

/** Whether a policy does something else early in the burn than late in it. */
export function followsTheBurn(policy: Policy): boolean {
  const values = ([0, 1] as const).flatMap((side) => (["kp", "kd"] as const).map((gain) => gainsOf(policy, side).map((g) => g[gain])));
  return values.some((v) => Math.max(...v) - Math.min(...v) > 0.1 * Math.max(...v.map(Math.abs)));
}

/** rad; rockets sway by more than that in a breeze. */
const OFF_CENTRE = 0.02;

/** What stands out about the gains of a policy, in a sentence each. */
export function remarksOn(policy: Policy): string[] {
  const [x, y] = ([0, 1] as const).map((side) => gainsOf(policy, side)) as [Gains[], Gains[]];
  const middle = Math.floor(x.length / 2);
  const [a, b] = [x[middle]!.kp, y[middle]!.kp];
  const remarks: string[] = [];
  if (Math.min(a, b) <= 0) return ["It does not push back when the rocket leans, at least on one side. It has not learned to fly yet."];
  const lean = Math.hypot(x[middle]!.centre ?? 0, y[middle]!.centre ?? 0);
  if (lean > OFF_CENTRE) remarks.push(`It centres the nozzle at a tilt of ${formatNumber((lean * 180) / Math.PI, 2)}° instead of upright, so that is about where the rockets end up.`);
  if (Math.max(a, b) > 1.3 * Math.min(a, b)) remarks.push("It holds one side much better than the other. The rocket is the same on all sides, so this will even out with more training.");
  if (followsTheBurn(policy)) {
    const [first, last] = [x[0]!.kp + y[0]!.kp, x.at(-1)!.kp + y.at(-1)!.kp];
    remarks.push(last > first ? "It pushes harder as the burn goes on, when speed and air forces grow." : "It pushes less as the burn goes on.");
  }
  return remarks;
}

// --- where the rockets are --------------------------------------------------------------------------------

/** s over which the rate of a tilt is measured. */
const SPAN = 0.03;

/** Tilt and tilt rate towards one side of every rocket that is flying, as pairs. */
export function statesOf(crowd: Crowd, side: Side, time: number): number[] {
  const state = blankState();
  const lean = ([x, y, z, w]: readonly number[]): number => {
    // Direction of the zenith in body axes. A rocket leans away from it.
    const [ux, uy, uz] = [2 * (x! * z! - y! * w!), 2 * (y! * z! + x! * w!), 1 - 2 * (x! * x! + y! * y!)];
    const across = Math.hypot(ux, uy);
    return across < 1e-9 ? 0 : (-(side === 0 ? ux : uy) / across) * Math.atan2(across, uz);
  };
  const points: number[] = [];
  for (let n = 0; n < crowd.count; n++) {
    if (time < crowd.start[n]! + SPAN || time > crowd.end[n]!) continue;
    const now = lean(stateAt(crowd, n, time, state).quaternion);
    points.push(now, (now - lean(stateAt(crowd, n, time - SPAN, state).quaternion)) / SPAN);
  }
  return points;
}
