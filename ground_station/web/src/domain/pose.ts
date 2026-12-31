import { Quaternion, Vector3 } from "three";
import type { Quat, RocketPose, Vec3 } from "@studio/scene/frames";
import { interpolateQuaternion, locate, type Location } from "@studio/lib/sample";
import type { Columns } from "../live/table";
import { ROCKET } from "./mesh";
import { inFlight, phaseCode, phaseOf } from "./phases";

const RAD = Math.PI / 180;

/**
 * The firmware's `gimbal` [x, y], deg, as the direction of the thrust that RocketPose wants, rad. The end of the nozzle
 * is at [x, -y] in body axes, and the thrust points the other way.
 */
export const thrustOf = ([x, y]: readonly [number, number]): [number, number] => [-x * RAD || 0, y * RAD || 0];

/** Drawn thrust while the motor burns, N; nothing measures it. */
const THRUST = 15;

/** Averaged over this time around a moment, s: the height of a barometer trembles. */
const SMOOTH = 0.12;

/** "attitude": it stands on the pad and leans. "height": it also climbs. "auto": the second while it flies. */
export type RocketMode = "attitude" | "height" | "auto";

const at = (values: ArrayLike<number> | null, { index, fraction }: Location): number => {
  if (!values || values.length === 0) return NaN;
  const a = values[index]!;
  const b = values[Math.min(index + 1, values.length - 1)]!;
  return Number.isNaN(b) || fraction === 0 ? a : a + (b - a) * fraction;
};

function mean(values: ArrayLike<number> | null, t: ArrayLike<number>, from: number, to: number): number {
  if (!values) return NaN;
  let [sum, count] = [0, 0];
  for (let i = locate(t, from).index; i < values.length && t[i]! <= to; i++) {
    if (Number.isNaN(values[i]!)) continue;
    sum += values[i]!;
    count++;
  }
  return sum / count;
}

/** Lowest point of the rocket below its centre of mass, m, so that it can stand or lie on the ground. */
export function depthBelow(quaternion: Quat): number {
  const turn = new Quaternion(...quaternion);
  const axis = new Vector3(0, 0, 1).applyQuaternion(turn);
  const across = Math.sqrt(Math.max(0, 1 - axis.z * axis.z));
  const lowest = (station: number, radius: number) => (station - ROCKET.cg) * axis.z - radius * across;
  return -Math.min(lowest(ROCKET.nozzle, 0.0125), lowest(0, ROCKET.radius), lowest(ROCKET.shoulder, ROCKET.radius), lowest(ROCKET.length, 0));
}

/** Where to draw the rocket at a time of the tables. Null while there is no attitude. */
export function rocketPose(source: Columns, time: number, mode: RocketMode): RocketPose | null {
  const t = source.column("t");
  if (!t || t.length === 0 || Number.isNaN(time)) return null;
  const place = locate(t, time);
  let { index } = place;
  const [qx, qy, qz, qw] = ["qx", "qy", "qz", "qw"].map((name) => source.column(name));
  if (!qx || !qy || !qz || !qw) return null;
  while (index > 0 && Number.isNaN(qw[index]!)) index--; // over a gap it keeps its last attitude
  if (Number.isNaN(qw[index]!)) return null;
  const next = index === place.index && index + 1 < t.length && !Number.isNaN(qw[index + 1]!) ? index + 1 : index;
  const rows = [index, next].flatMap((i) => [qx[i]!, qy[i]!, qz[i]!, qw[i]!]);
  const quaternion = interpolateQuaternion(rows, { index: 0, fraction: next === index ? 0 : place.fraction });

  const phase = phaseOf(source.column("phase")?.[index]);
  const climbs = mode === "height" || (mode === "auto" && inFlight(phase));
  const altitude = climbs ? mean(source.column("altitude"), t, time - SMOOTH, time + SMOOTH) : 0;
  const ground = depthBelow(quaternion);
  const gimbal = [at(source.column("gimbal_x"), place), at(source.column("gimbal_y"), place)] as [number, number];
  const position: Vec3 = [0, 0, Math.max(ground, (Number.isFinite(altitude) ? altitude : 0) + ground)];
  return {
    position,
    quaternion,
    cg: ROCKET.cg,
    gimbal: gimbal.every(Number.isFinite) ? thrustOf(gimbal) : [0, 0],
    thrust: phase !== null && phaseCode(phase) === phaseCode("BOOST") ? THRUST : 0,
  };
}
