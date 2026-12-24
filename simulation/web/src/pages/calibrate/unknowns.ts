import type { VehicleSpec } from "../../api/specs";
import type { LogReading, ParameterInfo } from "../../api/types";
import { isSteered } from "../../domain/controllers";
import { parameterUnit } from "../../domain/parameters";
import { formatNumber } from "../../lib/format";
import { displayUnit, unitLabel } from "../../lib/units";
import { AVERAGE_THRUST } from "./calibration";

/** What a calibration can find out, what this log says something about, and what to look for first. */

export interface Unknown {
  /** Name of the episode parameter. */
  parameter: string;
  /** What to ask for: all of it, or the components that mean something. */
  asks: string[];
  label: string;
  /** What it is, for somebody who builds rockets. */
  about: string;
}

export interface UnknownGroup {
  id: "motor" | "gimbal" | "mass" | "aero" | "air" | "launch" | "recovery";
  title: string;
  unknowns: Unknown[];
}

const one = (parameter: string, label: string, about: string, asks: string[] = [parameter]): Unknown => ({ parameter, asks, label, about });

/** Everything but what belongs to a simulated flight computer, and the delay of the ignition: the clock of a record starts with the liftoff. */
const ALL: UnknownGroup[] = [
  {
    id: "motor", title: "Motor", unknowns: [
      one("thrust_scale", "Total impulse", "All of its push, thrust times time. Two motors of one type differ by some percent."),
      one("burn_time_scale", "Burn time", "How long it burns. With the same total impulse, a motor that burns longer pushes less."),
      one("propellant_mass_scale", "Propellant mass", "What the motor loses while it burns. Scales tell it better, before and after the flight."),
      one("thrust_misalign", "Thrust misalignment", "The motor points askew. A nozzle whose zero is off does the same."),
      one("thrust_offset", "Thrust off the axis", "The motor sits beside the axis of the rocket."),
    ],
  },
  {
    id: "gimbal", title: "Gimbal", unknowns: [
      one("gimbal_bias", "Gimbal zero", "Where the nozzle points when it is told to stand in the middle."),
      one("gimbal_gain", "Gimbal travel", "How far the nozzle turns for each degree that it is told to."),
      one("gimbal_tau_scale", "Servo lag", "How far the nozzle trails behind its commands."),
      one("gimbal_rate_scale", "Servo speed", "How fast the nozzle can turn at most."),
      one("gimbal_backlash", "Gimbal free play", "Play in the linkage beyond that in the vehicle file."),
      one("control_delay", "Command delay", "How much later than assumed a command gets to the servo."),
    ],
  },
  {
    id: "mass", title: "Mass", unknowns: [
      one("dry_mass_scale", "Airframe mass", "What the rocket weighs without its motor. Scales tell it better."),
      one("cg_offset", "Centre of gravity", "Where the rocket balances without its motor. An edge to balance it on tells it better."),
      one("inertia_scale", "Inertia", "How hard the rocket is to turn."),
    ],
  },
  {
    id: "aero", title: "Aerodynamics", unknowns: [
      one("ca_scale", "Drag", "How much the air holds the rocket back."),
      one("cn_scale", "Normal force", "How hard the air pushes sideways when the rocket flies askew."),
      one("cp_shift", "Centre of pressure", "Where that push acts."),
      one("damping_scale", "Aerodynamic damping", "How much the air slows a turn down."),
      one("roll_moment_bias", "Roll moment", "What makes the rocket spin, such as fins that do not stand quite straight."),
    ],
  },
  {
    id: "air", title: "Air", unknowns: [
      one("wind_offset", "Wind not in the weather", "A steady wind on top of the one that is set.", ["wind_offset.east", "wind_offset.north"]),
      one("density_scale", "Air density", "A thermometer and a barometer at the pad tell it better."),
    ],
  },
  { id: "launch", title: "Launch", unknowns: [one("launch_tilt", "Lean of the guide", "How far the rail or rod leaned from where it is set to point.")] },
  {
    id: "recovery", title: "Recovery", unknowns: [
      one("chute_cd_scale", "Canopy drag", "How much the parachute holds the rocket back. The way down is compared as well then."),
      one("deploy_delay", "Opening delay", "How much later than set the parachute opens."),
    ],
  },
];

/** What a log has to hold for a steered flight to be flown again; mirrors NEEDED in ember_sim/sysid/replay.py. */
const ATTITUDE = ["quaternion.x", "quaternion.y", "quaternion.z", "quaternion.w", "omega.x", "omega.y", "gimbal_command.x", "gimbal_command.y"];
const FORCES = ["specific_force.z", "load_factor", "acceleration.up"];
/** s after the highest point that make a descent. */
const DESCENT = 3;

/** What matters about a log and a rocket for the question what can be found out. */
export interface Situation {
  /** The vehicle has a gimbal, so it is compared only while something steers it. */
  steered: boolean;
  /** The log tells what the flight computer knew and did. */
  followed: boolean;
  forces: boolean;
  position: boolean;
  descent: boolean;
  parachute: boolean;
}

export function situationOf(log: Pick<LogReading, "signals" | "apogee">, vehicle: VehicleSpec): Situation {
  const has = (name: string) => name in log.signals;
  const end = Math.max(...Object.values(log.signals).map((s) => s.time.at(-1) ?? 0));
  return {
    steered: isSteered(vehicle), followed: ATTITUDE.every(has), forces: FORCES.some(has), position: has("position.east") && has("position.north"),
    descent: log.apogee !== null && end - log.apogee > DESCENT, parachute: vehicle.stages.some((stage) => stage.parts.some((part) => part.type === "parachute" || part.type === "streamer")),
  };
}

/** What can be asked for about such a rocket. */
export const offered = ({ steered, parachute }: Situation): UnknownGroup[] => ALL.filter(({ id }) => (id !== "gimbal" || steered) && (id !== "recovery" || (parachute && !steered)));

/** Why this log cannot tell anything about a group. */
export function obstacleTo(group: UnknownGroup["id"], { followed, descent }: Situation): string | null {
  if (group === "gimbal" && !followed) return "Needs attitude, rates and nozzle commands, which this log does not have";
  if (group === "recovery" && !descent) return "The log ends before the way down";
  return null;
}

/** What to look for first: what usually differs most, as far as this log shows it. */
export function proposed({ steered, followed, forces, position }: Situation): string[] {
  const motor = ["thrust_scale", ...(forces ? ["burn_time_scale"] : [])];
  if (steered) return [...motor, ...(followed ? ["gimbal_bias", "gimbal_gain"] : [])];
  return [...motor, "ca_scale", ...(position ? ["wind_offset.east", "wind_offset.north"] : [])];
}

/** What of the wanted ones can be asked for in this situation, in the order of the form. */
export const usable = (wanted: readonly string[], situation: Situation): string[] =>
  offered(situation).filter(({ id }) => !obstacleTo(id, situation)).flatMap((g) => g.unknowns.flatMap((u) => u.asks)).filter((name) => wanted.includes(name));

/** "±5 %": how far a parameter is usually off. */
export function spreadText({ nominal, spread, ...parameter }: Pick<ParameterInfo, "nominal" | "spread" | "unit">): string {
  const factor = parameter.unit === "x";
  const { unit, scale } = factor ? { unit: "%", scale: 100 } : displayUnit(parameterUnit(parameter));
  const [low, high] = spread.map((v) => (v - nominal) * scale) as [number, number];
  const label = unit === "deg" ? "°" : unit === "-" ? "" : ` ${unitLabel(unit)}`;
  if (Math.abs(low + high) < 1e-3 * high) return `±${formatNumber(high, 2)}${label}`;
  return low === 0 ? `up to ${formatNumber(high, 2)}${label}` : `-${formatNumber(-low, 2)} to +${formatNumber(high, 2)}${label}`;
}

/** Unit and usual value of a parameter or of one of its components, to say how far a value is from that. */
export function kindOf(name: string, parameters: readonly ParameterInfo[] | null): { unit: string; usual: number } {
  const known = parameters?.find((p) => p.name === name.split(".")[0]);
  return { unit: known?.unit ?? "", usual: known?.nominal ?? 0 };
}

const LABELS = new Map([...ALL.flatMap((g) => g.unknowns).map((u) => [u.parameter, u.label] as const), [AVERAGE_THRUST, "Average thrust"]]);

/** Whether an episode parameter belongs to a group. */
export const isIn = ({ unknowns }: UnknownGroup, parameter: string): boolean => unknowns.some((u) => u.parameter === parameter);

/** What some episode parameters are about, in the order of the form. */
export const groupsOf = (parameters: readonly string[]): UnknownGroup[] => ALL.filter((group) => parameters.some((name) => isIn(group, name)));

/** Name of an episode parameter on this page, with that of its component: "Gimbal zero, x". */
export function unknownLabel(name: string): string {
  const [parameter = "", component] = name.split(".");
  const label = LABELS.get(parameter);
  if (!label) return name;
  return component ? `${label}, ${component}` : label;
}

/** The names of a calibration in a text of the server, in the words of this page. */
export const withLabels = (text: string): string => text.replace(/\b[a-z]+(?:_[a-z]+)+(?:\.(?:x|y|z|east|north|up))?\b/g, (name) => (LABELS.has(name.split(".")[0]!) ? unknownLabel(name).toLowerCase() : name));
