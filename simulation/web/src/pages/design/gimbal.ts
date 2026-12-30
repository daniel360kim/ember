import type { MotorMount, VehicleSpec } from "../../api/specs";
import type { Analysis } from "../../api/types";
import { boreOf } from "./sizes";
import { serverName } from "./places";

const RAD = Math.PI / 180;

/** Steepest tilt of a gimbal with crossed axes, with both of them at their limit, rad. A polar mount tilts no further than its limit. */
export const cornerAngle = (limitDeg: number): number => Math.atan(Math.SQRT2 * Math.tan(limitDeg * RAD));

export interface Clearance {
  /** Sideways travel of the nozzle and of the front of the motor at full deflection of one axis, or full tilt of a polar mount, m. */
  nozzle: number;
  front: number;
  /** Smallest gap between motor and airframe at the steepest tilt, m; null when nothing is around the motor. */
  gap: number | null;
  /** Deflection of each axis, or tilt of a polar mount, at which the motor touches the airframe, deg; null when it never does. */
  touches: number | null;
}

/** Whether the motor can swing inside the airframe. */
export function clearanceOf(spec: VehicleSpec, mountPath: string, mount: MotorMount, analysis: Analysis): Clearance | null {
  const name = serverName(spec, mountPath);
  const motor = analysis.motors.find((m) => m.mount === name);
  if (!mount.gimbal || !motor) return null;
  const stage = spec.stages[Number(mountPath.split(".")[1])]!;
  const stations = stage.body.map((c, i) => ({ c, span: analysis.stations[serverName(spec, `${mountPath.split(".").slice(0, 2).join(".")}.body.${i}`)!] }));
  const tail = Math.min(...stations.map(({ span }) => span?.[0] ?? Infinity));
  if (!Number.isFinite(tail)) return null;
  const pivot = mount.gimbal.pivot;
  const reach = Math.max(...mount.positions.map(([x, y]) => Math.hypot(x, y)), 0) + motor.diameter / 2;
  // The corners of the case, as distances from the pivot along the axis.
  const ends = [mount.station - pivot, mount.station + motor.length - pivot];
  const room = ends.map((end) => {
    const z = tail + pivot + end;
    const around = stations.find(({ span }) => span && z >= span[0] - 1e-6 && z <= span[1] + 1e-6);
    // Behind the tail there is nothing to hit, but the rim of the tube is still in the way.
    return boreOf((around ?? stations.reduce((a, b) => ((a.span?.[0] ?? 0) < (b.span?.[0] ?? 0) ? a : b))).c) / 2;
  });
  const gapAt = (angle: number) => Math.min(...ends.map((end, i) => room[i]! - Math.abs(end) * Math.sin(angle) - reach * Math.cos(angle)));
  const limit = mount.gimbal.limit_deg;
  const steepest = mount.gimbal.mount?.type === "polar" ? (deg: number) => deg * RAD : cornerAngle;
  let touches: number | null = null;
  if (gapAt(steepest(limit)) < 0) {
    let [low, high] = [0, limit];
    for (let i = 0; i < 40; i++) {
      const middle = (low + high) / 2;
      if (gapAt(steepest(middle)) < 0) high = middle;
      else low = middle;
    }
    touches = low;
  }
  const slope = Math.sin(limit * RAD);
  return { nozzle: Math.abs(ends[0]!) * slope, front: Math.abs(ends[1]!) * slope, gap: gapAt(steepest(limit)), touches };
}
