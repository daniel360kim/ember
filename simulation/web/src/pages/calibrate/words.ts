import type { SimulatedFlight } from "../../api/types";
import { parameterUnit } from "../../domain/parameters";
import { formatNumber, sentence } from "../../lib/format";
import { displayUnit, unitLabel } from "../../lib/units";
import { AVERAGE_THRUST, hasForces, type Calibration, type Estimate } from "./calibration";
import { unknownLabel } from "./unknowns";

/** What estimates mean, in the words of somebody who builds rockets. */

// --- numbers --------------------------------------------------------------------------------------------

/** How an estimate is read: factors as a difference in percent, everything else in the unit people use. */
export interface Reading {
  /** Difference from the usual value. */
  difference: number;
  deviation: number;
  /** "%", "°", "m/s" */
  unit: string;
}

const isFactor = ({ unit }: Pick<Estimate, "unit">): boolean => unit === "x";

/** An SI value of a parameter in the unit in which its difference is read. */
function read({ unit, usual }: Pick<Estimate, "unit" | "usual">, value: number): number {
  return isFactor({ unit }) ? 100 * (value / usual - 1) : (value - usual) * displayUnit(parameterUnit({ unit })).scale;
}

const readUnit = (estimate: Pick<Estimate, "unit">): string => (isFactor(estimate) ? "%" : unitLabel(displayUnit(parameterUnit(estimate)).unit));

export const readingOf = (e: Pick<Estimate, "unit" | "usual" | "value" | "deviation">): Reading => ({
  difference: read(e, e.value), deviation: isFactor(e) ? (100 * e.deviation) / e.usual : e.deviation * displayUnit(parameterUnit(e)).scale, unit: readUnit(e),
});

/** Decimals that an uncertainty deserves: two digits if it starts with a one, else one. */
export function decimalsOf(deviation: number): number {
  if (!(deviation > 0)) return 2;
  const power = Math.floor(Math.log10(deviation));
  return Math.min(Math.max((deviation / 10 ** power < 1.95 ? 1 : 0) - power, 0), 4);
}

/** A liftoff on the clock of a log, as exactly as it is known. */
export const liftoffText = ({ time, uncertainty }: { time: number; uncertainty: number }): string => (uncertainty > 0 ? time.toFixed(decimalsOf(uncertainty)) : formatNumber(time, 6));

/** 4.7 and "%" to "4.7 %", 0.5 and "°" to "0.5°". A line never ends between a number and its unit. */
const withUnit = (text: string, unit: string): string => (unit === "" ? text : unit === "°" ? `${text}°` : `${text}\u00a0${unit}`);

const signed = (value: number, decimals: number): string => `${value < 0 ? "-" : "+"}${Math.abs(value).toFixed(decimals)}`;

/** "-4.7 ± 0.8 %" */
export function readingText(e: Pick<Estimate, "unit" | "usual" | "value" | "deviation">): string {
  const { difference, deviation, unit } = readingOf(e);
  const decimals = decimalsOf(deviation);
  return withUnit(`${signed(difference, decimals)} ± ${deviation.toFixed(decimals)}`, unit);
}

/** "-4.7 %": a value of a parameter without its uncertainty. */
export function differenceText(e: Pick<Estimate, "unit" | "usual">, value: number): string {
  const difference = read(e, value);
  return withUnit(`${difference < 0 ? "-" : "+"}${formatNumber(Math.abs(difference), 2)}`, readUnit(e));
}

/** "gimbal zero +0.5° and -0.3°": the same with the name of the parameter, and with all of its components. */
export const namedDifference = (name: string, kind: Pick<Estimate, "unit" | "usual">, values: readonly number[]): string =>
  `${unknownLabel(name).toLowerCase()} ${values.map((value) => differenceText(kind, value)).join(" and ")}`;

/** "With 95 percent probability between -6.2 and -3.2 %. Usually within 5 %.": the numbers behind the picture of an estimate. */
export function intervalText(e: Estimate): string {
  const { deviation, unit } = readingOf(e);
  const decimals = decimalsOf(deviation);
  const [low, high] = e.interval.map((v) => signed(read(e, v), decimals));
  const usual = isFactor(e) ? 100 * (Math.exp(e.spread) - 1) : e.spread * displayUnit(parameterUnit(e)).scale;
  return `With 95 percent probability between ${low} and ${withUnit(high!, unit)}. Usually within ${withUnit(formatNumber(usual, 2), unit)}.`;
}

// --- verdicts -------------------------------------------------------------------------------------------

/** "unknown": the record says next to nothing about it. */
export type Verdict = "different" | "same" | "unknown";

/** Below this share of the variance that is known away, the answer is hardly more than the question. */
const LEARNED = 0.5;
/** Usual spreads from the usual value beyond which a mistake is likelier than a rocket that is so different; mirrors ember_sim/sysid/calibrate.py. */
const SURPRISING = 3;

export function verdictOf({ usual, interval: [low, high], learned }: Estimate): Verdict {
  if (low > usual || high < usual) return "different";
  return learned < LEARNED ? "unknown" : "same";
}

/** Distance from the usual value, in usual spreads. */
export const distance = ({ unit, usual, spread, value }: Pick<Estimate, "unit" | "usual" | "spread" | "value">): number => (unit === "x" ? Math.log(value / usual) : value - usual) / spread;

export const isSurprising = (estimate: Estimate): boolean => Math.abs(distance(estimate)) > SURPRISING;

// --- sentences ------------------------------------------------------------------------------------------

/** For more and for less than usual, with the difference in place of the star, and for as much as usual. */
type Said = readonly [more: string, less: string, same: string];

const SAID: Record<string, Said> = {
  thrust_scale: ["the motor gave * more total impulse than its curve", "the motor gave * less total impulse than its curve", "the motor gave the total impulse of its curve"],
  burn_time_scale: ["the motor burned * longer than its curve", "the motor burned * shorter than its curve", "the motor burned as long as its curve"],
  [AVERAGE_THRUST]: ["the motor pushed * harder than its curve on average", "the motor pushed * less than its curve on average", "the motor pushed as hard as its curve on average"],
  propellant_mass_scale: ["the motor held * more propellant than its data say", "the motor held * less propellant than its data say", "the motor held as much propellant as its data say"],
  "thrust_misalign.x": ["the thrust pointed * askew, towards +x", "the thrust pointed * askew, towards -x", "the thrust pointed straight in x"],
  "thrust_misalign.y": ["the thrust pointed * askew, towards +y", "the thrust pointed * askew, towards -y", "the thrust pointed straight in y"],
  "thrust_offset.x": ["the thrust passed * beside the axis, towards +x", "the thrust passed * beside the axis, towards -x", "the thrust passed along the axis in x"],
  "thrust_offset.y": ["the thrust passed * beside the axis, towards +y", "the thrust passed * beside the axis, towards -y", "the thrust passed along the axis in y"],
  "gimbal_bias.x": ["the zero of the nozzle is off by *, which turns the thrust towards +x", "the zero of the nozzle is off by *, which turns the thrust towards -x", "the zero of the nozzle is right in x"],
  "gimbal_bias.y": ["the zero of the nozzle is off by *, which turns the thrust towards +y", "the zero of the nozzle is off by *, which turns the thrust towards -y", "the zero of the nozzle is right in y"],
  "gimbal_gain.x": ["in x the nozzle turns * further than the vehicle file says", "in x the nozzle turns * less far than the vehicle file says", "in x the nozzle turns as far as the vehicle file says"],
  "gimbal_gain.y": ["in y the nozzle turns * further than the vehicle file says", "in y the nozzle turns * less far than the vehicle file says", "in y the nozzle turns as far as the vehicle file says"],
  gimbal_tau_scale: ["the servo lags * more than assumed", "the servo lags * less than assumed", "the servo lags as much as assumed"],
  gimbal_rate_scale: ["the nozzle turned * faster than assumed at most", "the nozzle turned * slower than assumed at most", "the nozzle turned as fast as assumed"],
  gimbal_backlash: ["the linkage has * more play than the vehicle file says", "the linkage has * less play than the vehicle file says", "the linkage has the play of the vehicle file"],
  control_delay: ["commands get to the servo * later than assumed", "commands get to the servo * earlier than assumed", "commands get to the servo when they should"],
  dry_mass_scale: ["the airframe weighs * more than the vehicle file says", "the airframe weighs * less than the vehicle file says", "the airframe weighs what the vehicle file says"],
  "cg_offset.x": ["the centre of gravity lies * beside the axis, towards +x", "the centre of gravity lies * beside the axis, towards -x", "the centre of gravity lies on the axis in x"],
  "cg_offset.y": ["the centre of gravity lies * beside the axis, towards +y", "the centre of gravity lies * beside the axis, towards -y", "the centre of gravity lies on the axis in y"],
  "cg_offset.z": ["the centre of gravity lies * closer to the nose than computed", "the centre of gravity lies * closer to the tail than computed", "the centre of gravity lies where it was computed"],
  "inertia_scale.x": ["the airframe is * harder to turn about x than computed", "the airframe is * easier to turn about x than computed", "the inertia about x is as computed"],
  "inertia_scale.y": ["the airframe is * harder to turn about y than computed", "the airframe is * easier to turn about y than computed", "the inertia about y is as computed"],
  "inertia_scale.z": ["the airframe is * harder to roll than computed", "the airframe is * easier to roll than computed", "the inertia about the long axis is as computed"],
  ca_scale: ["the drag is * higher than in the vehicle file", "the drag is * lower than in the vehicle file", "the drag is as in the vehicle file"],
  cn_scale: ["the air pushes sideways * harder than computed", "the air pushes sideways * less than computed", "the air pushes sideways as computed"],
  cp_shift: ["the centre of pressure lies * closer to the nose than computed", "the centre of pressure lies * closer to the tail than computed", "the centre of pressure lies where it was computed"],
  damping_scale: ["the air slows turns * more than computed", "the air slows turns * less than computed", "the air slows turns as computed"],
  roll_moment_bias: ["the air spins the rocket about +z", "the air spins the rocket about -z", "nothing makes the rocket spin"],
  density_scale: ["the air was * denser than the weather says", "the air was * thinner than the weather says", "the air was as dense as the weather says"],
  "wind_offset.east": ["the air moved * faster to the east than the weather says", "the air moved * faster to the west than the weather says", "the wind from west or east was as the weather says"],
  "wind_offset.north": ["the air moved * faster to the north than the weather says", "the air moved * faster to the south than the weather says", "the wind from south or north was as the weather says"],
  "launch_tilt.x": ["the rail or rod leaned * further to the south than set", "the rail or rod leaned * further to the north than set", "the rail or rod leaned to north or south as set"],
  "launch_tilt.y": ["the rail or rod leaned * further to the east than set", "the rail or rod leaned * further to the west than set", "the rail or rod leaned to east or west as set"],
  chute_cd_scale: ["the parachute holds back * more than its size says", "the parachute holds back * less than its size says", "the parachute holds back as much as its size says"],
  deploy_delay: ["the parachute opened * later than set", "the parachute opened * earlier than set", "the parachute opened when it should"],
};

const fallback = (name: string): Said => [`${unknownLabel(name)} is * more than usual`, `${unknownLabel(name)} is * less than usual`, `${unknownLabel(name)} is as usual`];

function clause(estimate: Estimate, different: boolean): string {
  const [more, less, same] = SAID[estimate.name] ?? fallback(estimate.name);
  if (!different) return same;
  const { difference, deviation, unit } = readingOf(estimate);
  return (difference < 0 ? less : more).replace("*", withUnit(Math.abs(difference).toFixed(decimalsOf(deviation)), unit));
}

/** "the motor gave 4.7 % less thrust than its curve", without a capital letter, to be joined with others. */
export const clauseOf = (estimate: Estimate): string => clause(estimate, verdictOf(estimate) === "different");

/** "a", "a and b", "a, b and c" */
export const listed = (items: readonly string[]): string => (items.length < 2 ? items.join() : `${items.slice(0, -1).join(", ")} and ${items.at(-1)}`);

/** What an estimate says, as a sentence of its own. */
export function saying(estimate: Estimate): string {
  switch (verdictOf(estimate)) {
    case "different":
      return `${sentence(clauseOf(estimate))}.`;
    case "same": {
      const { difference, deviation } = readingOf(estimate);
      if (Math.abs(difference) > deviation) return `Perhaps ${clause(estimate, true)}. This log does not settle it.`;
      const farthest = Math.max(...estimate.interval.map((v) => Math.abs(read(estimate, v))));
      return `${sentence(clauseOf(estimate))}, give or take ${withUnit(formatNumber(farthest, farthest < 10 ? 1 : 2), readUnit(estimate))}.`;
    }
    case "unknown":
      return "This log hardly tells. It may be off by as much as usual.";
  }
}

/** Share of the force on the rocket that is too much for errors of the usual kind; mirrors _CONTRADICTION in ember_sim/sysid/calibrate.py. */
const CONTRADICTION = 0.3;
/** Chance of a height under which nobody believes that all is as usual. */
const UNLIKELY = 0.05;

export interface Headline {
  tone: "ok" | "warn" | "accent";
  title: string;
  /** What else is different, most unusual first. */
  others: Estimate[];
}

/** What the flight says about the rocket as a whole: what is most unusual, or that all is as expected. The wind of that day is not the point. */
export function headline({ parameters, errors, converged, chance, apogee, channels }: Pick<Calibration, "parameters" | "errors" | "converged" | "chance" | "apogee" | "channels">): Headline {
  const different = parameters.filter((e) => verdictOf(e) === "different").sort((a, b) => Number(a.of_the_day) - Number(b.of_the_day) || Math.abs(distance(b)) - Math.abs(distance(a)));
  if ((errors.force?.strength ?? 0) > CONTRADICTION) {
    return { tone: "warn", title: `These parameters do not explain ${hasForces(channels) ? "the flight" : "the climb that the altimeter shows"}`, others: different };
  }
  if (!converged) return { tone: "warn", title: "The fit ended before it was done", others: different };
  const [first, ...others] = different;
  if (first) return { tone: different.some(isSurprising) ? "warn" : "accent", title: sentence(clauseOf(first)), others };
  if ((chance ?? 1) >= UNLIKELY) return { tone: "ok", title: "The vehicle file fits this flight", others };
  const change = apogee ? apogee.recorded / apogee.before - 1 : 0;
  const what = change ? `flew ${formatNumber(100 * Math.abs(change), 2)} % ${change > 0 ? "higher" : "lower"} than` : "did not climb as";
  return { tone: "accent", title: `The rocket ${what} its file says, and the log does not tell why`, others };
}

// --- simulated flights ----------------------------------------------------------------------------------

/** What was put into a simulated flight, for one parameter or component of a calibration; null if that was nothing. */
export function putIn({ parameters }: SimulatedFlight, name: string): number | null {
  const { thrust_scale: impulse, burn_time_scale: time } = parameters as Record<string, number | undefined>;
  if (name === AVERAGE_THRUST) return impulse || time ? (impulse ?? 1) / (time ?? 1) : null;
  const [parameter = "", component] = name.split(".");
  const value = parameters[parameter];
  if (value === undefined) return null;
  if (!Array.isArray(value)) return value;
  const index = Math.max(["x", "y", "z"].indexOf(component ?? ""), ["east", "north", "up"].indexOf(component ?? ""));
  return value[index] ?? null;
}
