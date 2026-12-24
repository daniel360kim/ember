import type { MissionSpec, VehicleSpec } from "../../../api/specs";
import type { FlightEvent, Outcome } from "../../../api/types";
import { interpolate, locate } from "../../../lib/sample";
import type { Flight } from "../../../state/flights";

/** A simulated flight together with what was flown and how. */
export interface Flown {
  flight: Flight;
  /** The vehicle as it was then. */
  vehicle: VehicleSpec;
  mission: MissionSpec;
}

/** What the nozzle had to do while the motor burned. Angles in rad, times in s. */
export interface NozzleUse {
  /** Limit of each axis. */
  limit: number;
  /** Largest deflection of one axis that the controller asked for and that there is. */
  largest: number;
  /** How long the controller asked for as much as there is, and from when on. */
  atLimit: number;
  since: number | null;
  /** How often it went from one limit straight to the opposite one. */
  swings: number;
}

/** What can be read off a flight as a whole. Times in s, null for what did not happen. */
export interface FlightFacts {
  outcome: Outcome;
  /** A controller moved the nozzle. */
  steered: boolean;
  /** When it left the pad or the rail. */
  released: number | null;
  /** The last burnout on the way up. */
  burnout: number | null;
  apogee: number | null;
  nozzle: NozzleUse | null;
  /** Largest angle between the nose and where the guidance wants it under power, rad. Null if that is up: this is the tilt, which is in the summary. */
  error: number | null;
  /** When the air first met it from the side after burnout. */
  tumbles: number | null;
}

const RAD = Math.PI / 180;

/** m/s, up to which even a thin canopy opens without harm, and up to which a touchdown is a landing without any. Mirror GENTLE and SOFT in ember_sim.sim.statistics. */
export const GENTLE = 15;
export const SOFT = 2;

/** Mirrors ember_sim.sim.statistics.outcome. */
export function outcomeOf(events: readonly FlightEvent[]): Outcome {
  const names = new Set(events.map((e) => e.name));
  const ending = (["failed", "lost_control", "no_liftoff", "timeout"] as const).find((name) => names.has(name));
  if (ending) return ending;
  const down = events.find((e) => e.name === "landing");
  if (!down) return "ended";
  return names.has("deploy") || down.speed <= SOFT ? "landed" : "ballistic";
}

/** Value of a channel at a time; NaN when it was not recorded. */
export function readAt(flight: Flight, name: string, time: number, component = 0): number {
  const channel = flight.channel(name);
  return channel ? interpolate(channel.data, channel.size, locate(flight.time, time))[component]! : NaN;
}

/** Largest value of a channel between two times, by size; 0 when there is none. */
export function peakBetween(flight: Flight, name: string, from: number, to: number): number {
  const channel = flight.channel(name);
  let peak = 0;
  if (!channel) return peak;
  for (let i = locate(flight.time, from).index; i < flight.time.length && flight.time[i]! <= to; i++) {
    for (let k = 0; k < channel.size; k++) {
      const v = Math.abs(channel.data[i * channel.size + k]!);
      if (v > peak) peak = v;
    }
  }
  return peak;
}

/** The gimbal limit of the vehicle, rad. */
export function gimbalLimit(vehicle: VehicleSpec): number | null {
  const mount = vehicle.stages.flatMap((stage) => stage.motors).find((m) => m.gimbal);
  return mount?.gimbal ? mount.gimbal.limit_deg * RAD : null;
}

/** A command counts as the whole deflection from here on. */
const FULL = 0.99;

function nozzleUse({ flight, vehicle }: Flown, burnout: number): NozzleUse | null {
  const limit = gimbalLimit(vehicle);
  const command = flight.channel("gimbal_command");
  if (limit === null || !command) return null;
  let [atLimit, since, swings]: [number, number | null, number] = [0, null, 0];
  const side = [0, 0]; // of the limit that each axis was at last
  for (let i = 0; i + 1 < flight.time.length && flight.time[i]! < burnout; i++) {
    const axes = [0, 1].filter((k) => Math.abs(command.data[2 * i + k]!) >= FULL * limit);
    if (axes.length === 0) continue;
    since ??= flight.time[i]!;
    atLimit += flight.time[i + 1]! - flight.time[i]!;
    for (const k of axes) {
      const now = Math.sign(command.data[2 * i + k]!);
      if (side[k] === -now) swings++;
      side[k] = now;
    }
  }
  return { limit, largest: Math.min(limit, peakBetween(flight, "gimbal_command", 0, burnout)), atLimit, since, swings };
}

/** Beyond this angle of attack it no longer flies nose first, rad. */
const SIDEWAYS = 45 * RAD;
/** Below this share of the highest dynamic pressure the angle of attack means little. */
const FELT = 0.1;

function firstSideways(flight: Flight, from: number, to: number): number | null {
  const [alpha, pressure] = [flight.component("alpha"), flight.component("dynamic_pressure")];
  if (!alpha || !pressure) return null;
  const felt = FELT * pressure.reduce((a, b) => Math.max(a, b), 0);
  for (let i = locate(flight.time, from).index; i < flight.time.length && flight.time[i]! < to; i++) if (alpha[i]! > SIDEWAYS && pressure[i]! > felt) return flight.time[i]!;
  return null;
}

export function factsOf(flown: Flown): FlightFacts {
  const { flight, mission } = flown;
  const first = (name: string) => flight.events.find((e) => e.name === name)?.time ?? null;
  const apogee = first("apogee");
  const top = apogee ?? flight.duration;
  const burnout = flight.events.findLast((e) => e.name === "burnout" && e.time <= top)?.time ?? null;
  const released = first("rail_exit") ?? first("liftoff");
  const steered = mission.controller.type !== "none" && flight.channel("gimbal_command") !== null;
  const nozzle = steered ? nozzleUse(flown, burnout ?? top) : null;
  const opened = first("deploy") ?? Infinity;
  return {
    outcome: outcomeOf(flight.events),
    steered, released, burnout, apogee, nozzle,
    error: steered && released !== null && mission.guidance.type !== "vertical" ? peakBetween(flight, "attitude_error", released, burnout ?? top) : null,
    tumbles: burnout === null ? null : firstSideways(flight, burnout, Math.min(top, opened)),
  };
}
