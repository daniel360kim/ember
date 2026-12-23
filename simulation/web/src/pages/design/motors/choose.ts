import type { MotorMount, VehicleSpec } from "../../../api/specs";
import type { Analysis, MotorSummary } from "../../../api/types";
import { score } from "../../../lib/search";
import { componentAt, placeOf, serverName } from "../places";
import { boreOf } from "../sizes";

/** Finding a motor for a mount. */

export interface MotorFilter {
  text: string;
  /** Largest diameter, m; null for any. */
  widest: number | null;
  /** Exact diameter, m; null for any. */
  diameter: number | null;
  impulseClass: string;
  /** N s. */
  least: number | null;
  most: number | null;
}

export const ANY_MOTOR: MotorFilter = { text: "", widest: null, diameter: null, impulseClass: "", least: null, most: null };

/** Tubes are sold with a little play, and cases measured with a little paint. */
const PLAY = 0.0005;
/** Hardware of one nominal size differs by a millimetre between makers: 75 and 76 mm are the same. */
const SAME_SIZE = 0.0015;

export function matchMotors(motors: readonly MotorSummary[], filter: MotorFilter): MotorSummary[] {
  const { text, widest, diameter, impulseClass, least, most } = filter;
  return motors.filter(
    (m) =>
      (widest === null || m.diameter <= widest + PLAY) &&
      (diameter === null || Math.abs(m.diameter - diameter) <= SAME_SIZE) &&
      (impulseClass === "" || m.class === impulseClass) &&
      (least === null || m.impulse >= least) &&
      (most === null || m.impulse <= most) &&
      score(`${m.manufacturer} ${m.name} ${m.class}`, text) > 0,
  );
}

/** Nominal diameters there are motors for, m. */
export function sizesOf(motors: readonly MotorSummary[]): number[] {
  const sizes: number[] = [];
  for (const { diameter } of [...motors].sort((a, b) => a.diameter - b.diameter)) if (diameter - (sizes.at(-1) ?? -1) > SAME_SIZE) sizes.push(diameter);
  return sizes;
}

/** Order of the letters: 1/4A before A, AA after Z. */
export const classesOf = (motors: readonly MotorSummary[]): string[] => [...new Map([...motors].sort((a, b) => a.impulse - b.impulse).map((m) => [m.class, m])).keys()];

export interface Bay {
  /** What surrounds the motor. */
  name: string;
  diameter: number;
}

/** The narrowest thing a motor in this mount has to fit into: a motor tube, else the airframe. */
export function bayOf(spec: VehicleSpec, mountPath: string, analysis: Analysis | null): Bay | null {
  const { stage: s } = placeOf(mountPath);
  const stage = spec.stages[s]!;
  const span = analysis?.stations[serverName(spec, mountPath) ?? ""];
  const tail = analysis && stage.body.length ? analysis.stations[serverName(spec, `stages.${s}.body.${stage.body.length - 1}`)!]?.[0] : undefined;
  const mount = componentAt(spec, mountPath) as MotorMount | null;
  // Without a known motor, look at where its nozzle end is.
  const [aft, fore] = span ?? [(tail ?? 0) + (mount?.station ?? 0), (tail ?? 0) + (mount?.station ?? 0) + 0.05];
  const overlaps = (path: string) => {
    const at = analysis?.stations[serverName(spec, path) ?? ""];
    return at !== undefined && at[0] < fore - 1e-6 && at[1] > aft + 1e-6;
  };
  const around: Bay[] = [
    ...stage.parts.flatMap((p, i) => (p.type === "inner_tube" && overlaps(`stages.${s}.parts.${i}`) ? [{ name: p.name, diameter: p.diameter - 2 * p.wall_thickness }] : [])),
    ...stage.body.flatMap((c, i) => (overlaps(`stages.${s}.body.${i}`) ? [{ name: c.name, diameter: boreOf(c) }] : [])),
  ].filter((bay) => bay.diameter > 0);
  return around.sort((a, b) => a.diameter - b.diameter)[0] ?? null;
}

const G0 = 9.80665;

/** Mass and thrust of everything but the motors of one mount, to try others in it. */
export interface Rest {
  /** kg */
  mass: number;
  /** Average thrust of the other motors lit on the pad, N. */
  thrust: number;
  count: number;
  /** Lit on the pad. */
  lifts: boolean;
}

export function restOf(spec: VehicleSpec, mountPath: string, analysis: Analysis): Rest {
  const mount = componentAt(spec, mountPath) as MotorMount;
  const now = analysis.motors.find((m) => m.mount === serverName(spec, mountPath));
  const count = mount.positions.length;
  const lifts = mount.ignition.event === "launch";
  const thrust = (analysis.thrust_to_weight ?? 0) * analysis.mass.total * G0;
  return {
    mass: analysis.mass.total - (now ? count * now.mass : 0),
    thrust: Math.max(0, thrust - (now && lifts ? count * now.average_thrust : 0)),
    count, lifts,
  };
}

/** Thrust to weight on the pad with another motor; null for one that is lit later. */
export const thrustToWeight = (rest: Rest, motor: Pick<MotorSummary, "average_thrust" | "total_mass">): number | null =>
  rest.lifts ? (rest.thrust + rest.count * motor.average_thrust) / ((rest.mass + rest.count * motor.total_mass) * G0) : null;
