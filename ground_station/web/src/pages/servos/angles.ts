/** What the numbers of a servo mean for the nozzle. Angles in deg; `gimbal` puts the end of the nozzle at [x, −y] in body axes. */

import type { Mount, MountKind, NozzleServo } from "@/api/types";
import { show } from "@/domain/format";

export type NozzleName = "j6" | "j7";
export type Pair = readonly [number, number];
type Linkage = Pick<NozzleServo, "center" | "ratio" | "sign" | "low" | "high">;

export const RAD = Math.PI / 180;

/** What moves with each servo, as the ground station calls it everywhere. */
export const SERVOS: Record<MountKind, Record<NozzleName, { title: string; about: string }>> = {
  xy: {
    j6: { title: "Nozzle X", about: "Pushes the nozzle towards +X and −X" },
    j7: { title: "Nozzle Y", about: "Pushes the nozzle towards +Y and −Y" },
  },
  polar: {
    j6: { title: "Rotation", about: "Turns the plane in which the nozzle tilts" },
    j7: { title: "Tilt", about: "Tilts the nozzle in that plane, to both sides" },
  },
};

/** The body axis on which the end of the nozzle lies when an X/Y servo is on the positive side of its center. Y points the other way in `gimbal`. */
const SIDES: Record<NozzleName, [plus: string, minus: string]> = { j6: ["+X", "−X"], j7: ["−Y", "+Y"] };

/** The released firmware moves the nozzle servos in whole degrees and not further than this. */
export const OLD_FIRMWARE = { low: 60, high: 120 };

export const mountAngle = (cal: Linkage, servo: number): number => (servo - cal.center) / (cal.sign * cal.ratio);

/** How far the angle of the mount that a servo sets goes to each side. A quarter turn to both sides is every direction. */
export const travelOf = (servo: NozzleName, mount: Pick<Mount, "kind" | "limit">): number => (mount.kind === "polar" && servo === "j6" ? 90 : mount.limit);

/** Between which servo angles the nozzle works, whatever the limits say. */
export const workingRange = (cal: Linkage, travel: number): Pair => [cal.center - cal.ratio * travel, cal.center + cal.ratio * travel];

/** Direction in which the end of the nozzle points, from body +X towards +Y, −180 to 180. */
export const directionOf = ([x, y]: Pair): number => Math.atan2(-y || 0, x) / RAD;
export const tiltOf = ([x, y]: Pair): number => Math.hypot(x, y);

/** What was asked for, while the board says the same but for its rounding. Else a second change would start from a value that nobody asked for. */
export const asAsked = (value: number | null, asked: number | null, within: number): number | null =>
  value !== null && asked !== null && Math.abs(value - asked) <= within ? asked : value;

/** The `gimbal` that tilts the end of the nozzle towards a direction. In steps of the protocol and never further than asked. */
export function gimbalTowards(direction: number, tilt: number): [number, number] {
  const step = (v: number) => Math.trunc(v * 100 + Math.sign(v) * 1e-6) / 100 || 0;
  return [step(tilt * Math.cos(direction * RAD)), step(-tilt * Math.sin(direction * RAD))];
}

const WAYS = ["towards +X", "between +X and +Y", "towards +Y", "between −X and +Y", "towards −X", "between −X and −Y", "towards −Y", "between +X and −Y"];

/** The side of the body to which something points, in words. In body axes, as `lean` is. */
export const sideOf = ([x, y]: Pair): string => WAYS[(Math.round(Math.atan2(y, x) / (45 * RAD)) + 8) % 8]!;

/** What a servo angle means by the calibration: "x = 1.2°", "Plane at 34.0°". */
export function meaningOf(servo: NozzleName, kind: MountKind, cal: Linkage, angle: number): string {
  const value = mountAngle(cal, angle);
  if (kind === "xy") return `${servo === "j6" ? "x" : "y"} = ${show(value, "nozzle")}`;
  return servo === "j6" ? `plane at ${show(value, "angle")}` : `tilt ${show(value, "nozzle")}`;
}

export interface Warning {
  tone: "warn" | "neutral";
  text: string;
}

/** The firmware lets the plane of a polar mount stand at a stop for directions up to this far past it, before it turns round. */
const OVERSHOOT = 20;

/** What the limits take away from the nozzle, or null when it gets everywhere. */
export function limitWarning(servo: NozzleName, mount: Pick<Mount, "kind" | "limit">, cal: Linkage): Warning | null {
  if (!(cal.high > cal.low)) return { tone: "warn", text: "The lower limit has to be below the upper one." };
  if (cal.center < cal.low || cal.center > cal.high) {
    return { tone: "warn", text: `The center, ${show(cal.center, "servo")}, lies outside the limits: the nozzle could not stand straight.` };
  }
  const travel = travelOf(servo, mount);
  const [least, most] = [mountAngle(cal, cal.low), mountAngle(cal, cal.high)].sort((a, b) => a - b) as [number, number];
  if (mount.kind === "polar" && servo === "j6") {
    const missing = 180 - (Math.min(most, 180) - Math.max(least, -180));
    if (missing < 0.05) return null;
    const off = missing <= OVERSHOOT ? missing : Math.max(OVERSHOOT, missing / 2);
    return {
      tone: missing > OVERSHOOT ? "warn" : "neutral",
      text: `The servo turns ${show(180 - missing, "angle")} of the 180° it needs. Towards the rest the nozzle points up to ${show(off, "angle")} beside.`,
    };
  }
  const short = ([[most, 0], [-least, 1]] as const).filter(([reach]) => reach < travel - 0.05);
  if (!short.length) return null;
  const words = short.map(([reach, side]) => `${show(reach, "angle")} ${mount.kind === "xy" ? `towards ${SIDES[servo][side]}` : `to ${short.length === 2 && side ? "the other" : "one"} side`}`);
  return { tone: "warn", text: `The limits cut into the working range: the nozzle gets only ${words.join(" and ")}, not ${show(travel, "angle")}.` };
}
