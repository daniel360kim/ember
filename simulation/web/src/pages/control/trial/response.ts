import { column } from "../../../lib/sample";
import type { Flight } from "../../../state/flights";

/** What a kick did to a rocket, in the plane of the kick. */
export interface Response {
  time: ArrayLike<number>;
  /** Lean of the nose, deg, positive downwind. */
  lean: Float32Array;
  /** Nozzle angle in that plane as the servo has it, deg; positive turns the nose upwind, against a positive lean. */
  nozzle: Float32Array;
  /** Whether it was kept upright until burnout, else when it was lost, s. */
  lostAt: number | null;
  /** How far it swings beyond upright on its way back from the starting tilt, deg. */
  overshoot: number;
  /** Largest tilt after the gust has come, deg. */
  gusted: number;
  /** s after which it stays within `CALM` of upright; null if it never does. */
  settled: number | null;
  /** Root mean square of the tilt, deg. */
  rms: number;
  /** Largest deflection asked for, deg, and the share of the time spent at the stop. */
  deflection: number;
  atStop: number;
}

const DEG = 180 / Math.PI;
/** Beyond this tilt nobody expects it to come back, deg; the usual max_tilt_deg of a comparison. */
export const LOST = 45;
/** deg */
export const CALM = 1;

/** `limit`: of the nozzle, deg. `gust`: when it comes, s. */
export function responseOf(flight: Flight, limit: number, gust: number): Response {
  const { time, events } = flight;
  const quaternion = flight.channel("quaternion")!.data;
  const command = flight.channel("gimbal_command")!.data;
  const n = time.length;
  // The wind blows towards east, which is body x of a rocket that has not rolled.
  const lean = Float32Array.from({ length: n }, (_, i) => {
    const [x, y, z, w] = [0, 1, 2, 3].map((k) => quaternion[4 * i + k]!) as [number, number, number, number];
    return Math.atan2(2 * (x * z + w * y), 1 - 2 * (x * x + y * y)) * DEG;
  });
  const nozzle = column(flight.channel("gimbal")!.data, 2, 0).map((v) => v * DEG);
  const tilt = flight.component("tilt")!;
  const released = events.find((e) => e.name === "liftoff" || e.name === "rail_exit")?.time ?? 0;
  let [overshoot, gusted, squares, count, deflection, stopped, lastLoud, lostAt] = [0, 0, 0, 0, 0, 0, -1, null as number | null];
  for (let i = 0; i < n; i++) {
    if (time[i]! < released) continue;
    const now = tilt[i]! * DEG;
    if (now > LOST) lostAt ??= time[i]!;
    if (time[i]! < gust) overshoot = Math.max(overshoot, -lean[i]!);
    else gusted = Math.max(gusted, now);
    squares += now ** 2;
    count++;
    if (now > CALM) lastLoud = i;
    const asked = Math.max(Math.abs(command[2 * i]!), Math.abs(command[2 * i + 1]!)) * DEG;
    if (Number.isFinite(asked)) deflection = Math.max(deflection, Math.min(asked, limit));
    if (asked > 0.99 * limit) stopped++;
  }
  return { time, lean, nozzle, lostAt, overshoot, gusted, settled: lastLoud < n - 1 ? (lastLoud < 0 ? released : time[lastLoud + 1]!) : null, rms: Math.sqrt(squares / Math.max(1, count)), deflection, atStop: stopped / Math.max(1, count) };
}
