import { sourceOf } from "../../domain/weather";
import { hasForces, type Calibration, type CalibrationConfig } from "./calibration";
import { unknownLabel } from "./unknowns";
import { listed, verdictOf } from "./words";

/** What a log cannot tell apart, and what would tell it. */

/** What there was already in the log and in the setup of a calibration. */
export interface Known {
  /** Instruments. */
  forces: boolean;
  position: boolean;
  /** Measured on the ground: mass and balance, and the inertia. */
  weight: boolean;
  inertia: boolean;
  /** Wind and air of that day from a forecast or a sounding, and at least the air at the pad. */
  weather: boolean;
  air: boolean;
}

export function knownOf({ channels }: Pick<Calibration, "channels">, { vehicle, environment }: Pick<CalibrationConfig, "vehicle" | "environment">): Known {
  const measured = vehicle.stages.map((stage) => stage.measured);
  return {
    forces: hasForces(channels), position: channels.some((c) => c.name.startsWith("position.")),
    weight: measured.every((m) => m !== null), inertia: measured.every((m) => m !== null && m.inertia !== null),
    weather: sourceOf(environment) !== "hand", air: environment.atmosphere.model !== "standard",
  };
}

/** What tells a parameter without a flight, or with a better instrument on the next one. */
interface Remedy {
  text: string;
  /** Does not help where there was this already. */
  has?: keyof Known;
}

const ACCELEROMETER: Remedy = { text: "Fly an accelerometer along the rocket. It feels thrust while the motor burns and drag alone after that.", has: "forces" };
const SCALES: Remedy = { text: "Weigh the rocket without its motor and enter it as measured in the design. Mass is then in doubt by 1 % instead of 3 %.", has: "weight" };
const BENCH: Remedy = { text: "On the bench, command 0° and 3° in both directions and measure where the nozzle stands." };
const WEATHER: Remedy = { text: "Load the forecast or a sounding for the time of the flight.", has: "weather" };
const RECEIVER: Remedy = { text: "Fly a satellite receiver. Its track shows drift and lean.", has: "position" };
const THERMOMETER: Remedy = { text: "Enter temperature and pressure at the pad under the weather of that day.", has: "air" };
const LEVEL: Remedy = { text: "Measure the lean of the rail or rod before the launch." };
const BALANCE: Remedy = { text: "Balance the rocket without its motor on an edge and enter the centre of gravity as measured in the design.", has: "weight" };
const SWING: Remedy = { text: "Hang the rocket on two strings, let it twist and time it. That gives its inertia.", has: "inertia" };
const MOTOR: Remedy = { text: "Weigh the motor before and after the flight." };
const VIDEO: Remedy = { text: "Film the nozzle while it jumps from one side to the other." };
const FASTER: Remedy = { text: "Fly faster, or longer without thrust. At low speed the air hardly shows." };

const REMEDIES: Record<string, readonly Remedy[]> = {
  thrust_scale: [ACCELEROMETER], burn_time_scale: [ACCELEROMETER], propellant_mass_scale: [MOTOR], thrust_misalign: [BENCH], thrust_offset: [BENCH],
  gimbal_bias: [BENCH], gimbal_gain: [BENCH], gimbal_tau_scale: [VIDEO], gimbal_rate_scale: [VIDEO], gimbal_backlash: [VIDEO], control_delay: [VIDEO],
  dry_mass_scale: [SCALES], cg_offset: [BALANCE], inertia_scale: [SWING],
  ca_scale: [ACCELEROMETER, FASTER], cn_scale: [FASTER], cp_shift: [FASTER], damping_scale: [FASTER], roll_moment_bias: [FASTER],
  density_scale: [THERMOMETER], temperature_offset: [THERMOMETER], wind_scale: [WEATHER, RECEIVER], wind_offset: [WEATHER, RECEIVER], launch_tilt: [LEVEL, RECEIVER],
};

const parameterOf = (name: string): string => name.split(".")[0]!;

const remediesFor = (names: readonly string[], known: Known): string[] => [
  ...new Set(names.flatMap((name) => REMEDIES[parameterOf(name)] ?? []).filter((r) => !r.has || !known[r.has]).map((r) => r.text)),
];

export interface Doubt {
  /** The parameters it is about. */
  names: string[];
  text: string;
  /** What would settle it. */
  remedies: string[];
}

/** Two parameters that go together by more than this can hardly be told apart. */
const TIED = 0.9;

/** Labels in the middle of a sentence keep only the capital letters of names. */
const labels = (names: readonly string[]): string => listed(names.map((name, i) => (i === 0 ? unknownLabel(name) : unknownLabel(name).toLowerCase())));

/** What this log leaves open about the parameters that were asked for. */
export function doubtsOf(result: Pick<Calibration, "inseparable" | "correlations" | "parameters">, known: Known): Doubt[] {
  const { inseparable, correlations, parameters } = result;
  const doubts = inseparable.map(({ names }): Doubt => ({
    names, remedies: remediesFor(names, known),
    text: names.length > 1 ? `${labels(names)} act alike here. The log shows what they do together, and each one is only right if the others are near their usual values.` : `${labels(names)}: this log says next to nothing about it.`,
  }));
  const vague = parameters.filter((e) => verdictOf(e) === "unknown" && !inseparable.some(({ names }) => names.includes(e.name))).map((e) => e.name);
  if (vague.length > 0) doubts.push({ names: vague, text: `${labels(vague)}: this log says little about ${vague.length > 1 ? "them" : "it"}.`, remedies: remediesFor(vague, known) });
  const together = (a: string, b: string) => inseparable.some(({ names }) => names.includes(a) && names.includes(b));
  parameters.forEach(({ name }, i) =>
    parameters.slice(i + 1).forEach(({ name: other }, j) => {
      const tie = correlations[i]?.[i + 1 + j] ?? 0;
      if (Math.abs(tie) < TIED || together(name, other)) return;
      doubts.push({ names: [name, other], remedies: remediesFor([name, other], known), text: `${labels([name, other])} are hard to tell apart: ${tie > 0 ? "more of both" : "more of one and less of the other"} would explain the log almost as well.` });
    }),
  );
  return doubts;
}

/** What makes the estimates less certain although nobody has asked for it, and what would help. */
export function givensOf(result: Pick<Calibration, "given">, known: Known): { names: string[]; remedies: string[] } {
  const names = result.given.map((g) => g.name);
  return { names, remedies: remediesFor(names, known) };
}
