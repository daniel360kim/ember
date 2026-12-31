import type { MountKind, NozzleServo, ServoName } from "@/api/types";

/** The arithmetic of the calibration, without anything of the page in it. Angles in deg. */

export type NozzleServoName = Exclude<ServoName, "chute">;
/** What a servo of the nozzle has to know. */
export type Numbers = Omit<NozzleServo, "saved" | "calibrated">;
type Pair = readonly [number, number];

/** A servo goes this far, and a released firmware only this far with those of the nozzle. */
export const WHOLE: Pair = [0, 180];
export const RELEASED_FIRMWARE: Pair = [60, 120];

/** The horn sits on a shaft with 21 teeth. */
export const TOOTH = 360 / 21;

const RAD = Math.PI / 180;
export const clamp = (value: number, [low, high]: Pair): number => Math.min(Math.max(value, low), high);
const tenths = (value: number): number => Math.round(value * 10) / 10;

/* --- travel: how many servo degrees make one degree of the nozzle ----------------------------------- */

/** How far the nozzle should go to each side, deg: less is hard to read, more might touch the body tube. */
const TRAVEL = 4;
/** A ratio that nobody has measured is taken for no more than this: with half of the real one the nozzle would go twice as far. */
const UNMEASURED = 4;

/** Whole servo degrees to go to each side for the measurement, within the limits that the board has now. */
export function travelFor(center: number, ratio: number, measured: boolean, [low, high]: Pair): number {
  const wanted = TRAVEL * (measured ? ratio : Math.min(ratio, UNMEASURED));
  return Math.max(1, Math.floor(Math.min(wanted, center - low, high - center)));
}

export interface Travelled {
  /** Between the two ends. */
  total: number;
  /** From straight to each end; null when only the distance between the ends is known. */
  sides: Pair | null;
}

/** From what an angle gauge shows with the nozzle straight and at both ends. Many of them leave out the sign. */
export function fromGauge(straight: number, one: number, other: number): Travelled {
  const sides: Pair = [Math.abs(one - straight), Math.abs(other - straight)];
  return { total: sides[0] + sides[1], sides };
}

/** From the distance between the two places of a point on the nozzle, and how far that point is from the pivot. */
export const fromRuler = (distance: number, length: number): Travelled => ({ total: (2 * Math.atan(distance / 2 / length)) / RAD, sides: null });

export interface Judged {
  /** Servo degrees for one degree of the nozzle; null when what was measured cannot be right. */
  ratio: number | null;
  /** What is wrong or doubtful about it. */
  doubt: string | null;
}

const RATIOS: Pair = [1, 12];
/** Below this the nozzle has not moved, or not enough to tell. */
const HARDLY = 0.5;
/** A gauge that starts from zero never gets this far. */
const NOT_ZEROED = 20;

export function judgeTravel(by: number, { total, sides }: Travelled): Judged {
  if (sides && Math.min(...sides) > NOT_ZEROED) {
    return { ratio: null, doubt: "The gauge does not start from zero. Set it to zero with the nozzle straight, or type what it shows there." };
  }
  if (total < HARDLY) return { ratio: null, doubt: "The nozzle has hardly moved. Look whether the battery is connected and the rod sits on the horn." };
  const ratio = (2 * by) / total;
  if (ratio < RATIOS[0] || ratio > RATIOS[1]) {
    const much = ratio < RATIOS[0] ? "more" : "much less";
    return { ratio: null, doubt: `The nozzle would move ${much} than its servo: ${ratio.toFixed(1)} servo degrees for one of the nozzle. That cannot be right, so measure again.` };
  }
  if (sides && Math.abs(sides[0] - sides[1]) > Math.max(0.6, 0.15 * total)) {
    return {
      ratio: round(ratio),
      doubt: `${sides[0].toFixed(1)}° to one side but ${sides[1].toFixed(1)}° to the other. The nozzle was not straight in the middle, or something is in its way.`,
    };
  }
  return { ratio: round(ratio), doubt: null };
}

const round = (ratio: number): number => Math.round(ratio * 1000) / 1000;

/* --- limits --------------------------------------------------------------------------------------------- */

/** Servo degrees beyond what the nozzle needs, so that the end of its travel is not at the limit of the servo. */
const SPARE = 1;

/** Limits that let the nozzle go as far as the mount allows it. */
export const proposedLimits = (center: number, ratio: number, limit: number, within: Pair = WHOLE): [number, number] => [
  clamp(tenths(center - ratio * limit - SPARE), within),
  clamp(tenths(center + ratio * limit + SPARE), within),
];

/** How far the nozzle gets from straight, towards the lower and towards the upper limit. */
export const nozzleRoom = ({ center, ratio, low, high }: Numbers): [number, number] => [(center - low) / ratio, (high - center) / ratio];

/* --- the rotation of a polar mount ------------------------------------------------------------------------ */

/** Seen on the rocket, how far to turn for the measurement: a quarter if the servo gets that far, otherwise half of that. */
export const turnToMeasure = ({ center, ratio, low, high }: Numbers): 90 | 45 => (Math.max(center - low, high - center) >= 90 * ratio ? 90 : 45);

/** The servo angle at which the mechanism should have turned by so much, on the side where there is more room. */
export function turnedTo({ center, ratio, low, high }: Numbers, by: number): number {
  const side = high - center >= center - low ? 1 : -1;
  return clamp(tenths(center + side * by * ratio), [low, high]);
}

/** Turned by `moved` servo degrees, the mechanism has turned by `seen`. */
export function judgeTurn(moved: number, seen: number): Judged {
  const ratio = Math.abs(moved) / seen;
  if (!(ratio >= 0.5 && ratio <= 2)) return { ratio: null, doubt: `The servo has moved by ${Math.abs(moved).toFixed(1)}° for ${seen}° seen on the rocket. That cannot be right.` };
  const doubt = ratio < 0.8 || ratio > 1.25 ? "Most servos turn the mechanism by about as much as they move themselves. Look again whether it was that far." : null;
  return { ratio: round(ratio), doubt };
}

/** The directions that the rotation reaches, deg from body +x towards +y. The tilt goes to both sides, so half a turn is all of them. */
export function reachOf({ center, ratio, sign, low, high }: Numbers): [number, number] {
  const ends = [(low - center) / (sign * ratio), (high - center) / (sign * ratio)];
  return [Math.min(...ends), Math.max(...ends)];
}

/** How many of the 180 degrees of direction are out of reach. */
export const lostOf = ([from, to]: Pair): number => Math.max(0, 180 - (to - from));

/** Whether the horn would be nearer to the middle of the way of the servo if it sat one tooth further. */
export const toothWouldHelp = ({ center, low, high }: Numbers): boolean => Math.abs(center - (low + high) / 2) > TOOTH / 2 + 1;

/* --- steering ------------------------------------------------------------------------------------------------ */

export type Axis = "x" | "y";
export type Seen = "away" | "toward" | "sideways";

/**
 * The servo that decides to which side the nozzle goes when the rocket leans along an axis. With a polar mount that is the tilt for x,
 * where the rotation stands in its middle, and once this is right the rotation for y.
 */
export const servoFor = (kind: MountKind, axis: Axis): NozzleServoName => ((kind === "xy") === (axis === "x") ? "j6" : "j7");

export interface Leaning {
  axis: Axis;
  side: 1 | -1;
  angle: number;
}

/** Leaned this far, the nozzle moves enough to see. */
const LEANED = 4;

/** Along which axis somebody leans the rocket. Null while it is nearly upright or leans between two axes. */
export function leaningOf([x, y]: Pair): Leaning | null {
  const axis: Axis = Math.abs(x) >= Math.abs(y) ? "x" : "y";
  const [along, across] = axis === "x" ? [x, y] : [y, x];
  if (Math.abs(along) < LEANED || Math.abs(across) > Math.abs(along) / 2) return null;
  return { axis, side: along > 0 ? 1 : -1, angle: Math.abs(along) };
}

/* --- the parachute servo ---------------------------------------------------------------------------------------- */

/** Beyond the angle at which it lets go, so that it lets go for certain. */
const RELEASE_SPARE = 10;
const CHUTE_SPARE = 3;

/** The angle for "released", a little further than where the parachute was seen to let go. */
export const releasedBeyond = (stowed: number, letsGo: number): number => clamp(tenths(letsGo + (letsGo < stowed ? -RELEASE_SPARE : RELEASE_SPARE)), WHOLE);

/** Just outside the two angles that it needs. */
export const chuteLimits = (stowed: number, released: number): [number, number] => [
  clamp(tenths(Math.min(stowed, released) - CHUTE_SPARE), WHOLE),
  clamp(tenths(Math.max(stowed, released) + CHUTE_SPARE), WHOLE),
];

/* --- what somebody next to the rocket would see ----------------------------------------------------------------- */

/** From the angles of the simulated nozzle, signs of `gimbal`, to where its end is in body axes. */
export const endOf = ([x, y]: Pair): [number, number] => [x, -y];

/** What an angle gauge along the plane of the tilt shows. The side of +x counts as positive, and in the plane of y that of +y. */
export function tiltOf(nozzle: Pair): number {
  const [x, y] = endOf(nozzle);
  return Math.hypot(x, y) * (Math.sign(Math.abs(x) >= Math.abs(y) ? x : y) || 1);
}

/** The direction of the plane in which the nozzle tilts, from body +x towards +y, -90 to 90. Null when it is straight. */
export function planeOf(nozzle: Pair): number | null {
  const [x, y] = endOf(nozzle);
  if (Math.hypot(x, y) < 0.3) return null;
  const angle = Math.atan2(y, x) / RAD;
  return angle > 90 ? angle - 180 : angle <= -90 ? angle + 180 : angle;
}

/* --- firmware that keeps no calibration ----------------------------------------------------------------------------- */

const float = (value: number): string => `${Number.isInteger(value) ? value.toFixed(1) : value}f`;
const axisCal = ({ center, ratio, sign }: Numbers): string => `{${float(center)}, ${float(ratio)}, ${float(sign)}}`;

export const nozzleLine = (j6: Numbers, j7: Numbers): string => `AxisCal cal_x_${axisCal(j6)}, cal_y_${axisCal(j7)};`;

export const chuteLines = (stowed: number, released: number): string =>
  `static constexpr int DEPLOY_ANGLE_STOWED = ${Math.round(stowed)};\nstatic constexpr int DEPLOY_ANGLE_RELEASED = ${Math.round(released)};`;
