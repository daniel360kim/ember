import type { Parachute } from "../../../api/specs";
import type { FlightEvent } from "../../../api/types";
import { azimuthOf, compassPoint } from "../../../domain/weather";
import { formatNumber, formatQuantity, sentence } from "../../../lib/format";
import type { Tone } from "../../../ui";
import { peakBetween, readAt, type FlightFacts, type Flown } from "./facts";

/** One line of the flight log: something that happened, and what to think of it where that is not obvious. */
export interface LogEntry {
  id: string;
  time: number;
  title: string;
  /** m above ground and m/s at that moment. */
  altitude: number;
  speed: number;
  remark?: string;
  /** Of the remark. */
  tone?: Tone;
  /** Worth a label on the path. */
  marked: boolean;
}

type Remark = Pick<LogEntry, "remark" | "tone">;

const RAD = Math.PI / 180;
const G = 9.80665;

/** Leaving the guide at four times the wind speed, the usual rule, the air comes 14 degrees off the axis. */
const STEEP = 15 * RAD;
/** m/s; below this fins hardly hold a rocket straight. */
const FINS_WORK = 13;
/** m/s downwards under a canopy: gentle, and too hard for most airframes. */
const GENTLE = 5.5;
const HARD = 8;
/** The speed a canopy is suggested for, m/s. */
const AIM = 5;
/** Jerk of an opening canopy that breaks things, g. */
const JERK = 15;
/** Off its reference by this much under power: well held, and hardly in control any more. */
const HELD = 5 * RAD;
const LEANING = 15 * RAD;
/** A disturbance may push the nozzle from one limit to the other and back. More than that is the loop itself. */
const SWINGS = 3;
/** The attitude filter is worth mentioning from this error on. */
const ASTRAY = 1 * RAD;

const degrees = (angle: number): string => `${formatNumber(angle / RAD, 2)}°`;
const seconds = (time: number): string => `${formatNumber(time, 2)} s`;
const metres = (length: number): string => formatQuantity(length, { unit: "m" }, 3);

/** The log of a flight, in the order in which things happened. */
export function logOf(flown: Flown, facts: FlightFacts): LogEntry[] {
  const { flight } = flown;
  const several = new Set(flight.events.filter((e) => e.name === "ignition").map((e) => e.detail)).size > 1;
  const entries = joined(flight.events).map(({ event, atTop }, i): LogEntry => ({
    id: `${event.name} ${i}`, time: event.time, altitude: event.altitude, speed: event.speed, marked: MARKED.has(event.name),
    title: titleOf(event, several) + (atTop ? " at top speed" : ""), ...remarkOn(event, flown, facts),
  }));
  const extra = (id: string, time: number, title: string, remark: Remark): LogEntry => ({
    id, time, title, altitude: readAt(flight, "altitude", time), speed: readAt(flight, "speed", time), marked: false, ...remark,
  });
  if (facts.nozzle?.since != null) entries.push(extra("limit", facts.nozzle.since, "Nozzle at its limit", limitRemark(facts)));
  if (facts.tumbles !== null) {
    const stable = (flight.summary.min_stability ?? -1) > 0;
    entries.push(extra("tumbles", facts.tumbles, stable ? "Turns sideways" : "Tumbles", stable ? SIDEWAYS : TUMBLING));
  }
  return entries.sort((a, b) => a.time - b.time);
}

const MARKED = new Set(["rail_exit", "burnout", "max_speed", "separation", "apogee", "deploy", "landing", "lost_control", "timeout", "failed"]);

/** Top speed goes with a burnout next to it, and the highest air load with the top speed. */
function joined(events: readonly FlightEvent[]): { event: FlightEvent; atTop: boolean }[] {
  const fastest = events.find((e) => e.name === "max_speed");
  const near = (a: FlightEvent | undefined, b: FlightEvent) => a !== undefined && Math.abs(a.time - b.time) < 0.15;
  const host = events.find((e) => e.name === "burnout" && near(fastest, e));
  return events.filter((e) => e !== (host ? fastest : undefined) && !(e.name === "max_q" && near(fastest, e))).map((event) => ({ event, atTop: event === host }));
}

function titleOf({ name, detail }: FlightEvent, several: boolean): string {
  const of = several && detail ? ` of ${detail}` : "";
  switch (name) {
    case "ignition": return `Ignition${of}`;
    case "liftoff": return "Liftoff";
    case "rail_exit": return "Leaves the rail or rod";
    case "burnout": return `Burnout${of}`;
    case "max_speed": return "Top speed";
    case "max_q": return "Highest air load";
    case "separation": return `Drops ${detail}`;
    case "apogee": return "Apogee";
    case "deploy": return `${detail.charAt(0).toUpperCase()}${detail.slice(1)} opens`;
    case "landing": return "Lands";
    case "lost_control": return "Loses control";
    case "no_liftoff": return "Stays on the ground";
    case "timeout": return "Still in the air";
    case "failed": return "The computation stopped";
    default: return sentence(name);
  }
}

function remarkOn(event: FlightEvent, flown: Flown, facts: FlightFacts): Remark {
  switch (event.name) {
    case "rail_exit": return guideRemark(event, flown, facts);
    case "burnout": return event.time === facts.burnout ? burnRemark(event, flown, facts) : {};
    case "deploy": return openingRemark(event, flown);
    case "landing": return landingRemark(event, flown);
    case "lost_control": return lossRemark(facts);
    case "no_liftoff": return { remark: `${sentence(event.detail)}.`, tone: "danger" };
    case "timeout": return { remark: "The simulation gave up here. Its longest duration is one of the numerics.", tone: "warn" };
    case "failed": return { remark: "The equations could not be integrated any further.", tone: "danger" };
    default: return {};
  }
}

function guideRemark({ time, speed }: FlightEvent, { flight }: Flown, { steered }: FlightFacts): Remark {
  const wind = Math.hypot(readAt(flight, "wind", time, 0), readAt(flight, "wind", time, 1));
  const angle = Math.atan2(wind, speed);
  if (angle > STEEP) return { remark: `Slow in this wind: the air meets it ${degrees(angle)} off its axis${steered ? ", and only the gimbal holds it straight" : " and turns it into the wind"}.`, tone: "warn" };
  if (!steered && speed < FINS_WORK) return { remark: `Slow. Fins need about ${FINS_WORK} m/s to hold it straight.`, tone: "warn" };
  return {};
}

function burnRemark({ time }: FlightEvent, { flight, mission }: Flown, { steered, error }: FlightFacts): Remark {
  if (!steered) {
    const margin = flight.summary.min_stability;
    if (margin != null && margin < 1) return { remark: `Its static margin went down to ${formatNumber(margin, 2)} calibres. One to two are usual.`, tone: margin < 0 ? "danger" : "warn" };
    return error > LEANING ? { remark: `It leans ${degrees(error)} by now.`, tone: "neutral" } : {};
  }
  const target = mission.guidance.type === "vertical" ? "vertical" : "its reference";
  const held = error <= HELD ? `Never more than ${degrees(error)} off ${target} until here.` : `Up to ${degrees(error)} off ${target} on the way.`;
  const astray = readAt(flight, "nav_attitude_error", time - 0.02);
  const filter = astray > ASTRAY ? ` The attitude filter is ${degrees(astray)} off by now, and the rocket follows the filter.` : "";
  return { remark: held + filter, tone: error <= HELD ? "ok" : error <= LEANING ? "neutral" : "warn" };
}

function limitRemark({ nozzle, outcome }: FlightFacts): Remark {
  const { atLimit, swings } = nozzle!;
  const tone = outcome === "lost_control" ? "danger" : atLimit > 0.05 ? "warn" : "neutral";
  if (swings >= SWINGS) return { remark: `It swings from one limit to the other ${swings} times: the control loop is unstable.`, tone };
  return { remark: `For ${seconds(atLimit)} in all while the motor burns. It cannot push back harder than that.`, tone };
}

const SIDEWAYS: Remark = { remark: "The air meets it from the side, which its fins should prevent.", tone: "warn" };
const TUMBLING: Remark = { remark: "Nothing steers it once the motor is out, and without fins the air turns it around. That is normal for this kind of rocket.", tone: "neutral" };

function lossRemark({ steered, nozzle }: FlightFacts): Remark {
  return { remark: whyLost(steered, nozzle), tone: "danger" };
}

function whyLost(steered: boolean, nozzle: FlightFacts["nozzle"]): string {
  if (!steered) return "Nothing steers it, and the air turns it over.";
  if (!nozzle || nozzle.atLimit <= 0.05) return "The nozzle still had room to move, so it is the controller that let go. Its gains may be too low.";
  if (nozzle.swings >= SWINGS) return "The nozzle swung from limit to limit and pushed it over. Lower gains or a faster servo may calm the loop.";
  return `The nozzle was at its limit for ${seconds(nozzle.atLimit)}: the air pushed harder than the gimbal can.`;
}

function openingRemark({ time, speed }: FlightEvent, { flight }: Flown): Remark {
  const jerk = peakBetween(flight, "load_factor", time, time + 2) / G;
  return jerk > JERK ? { remark: `Opens hard: ${formatNumber(jerk, 2)} g at ${formatNumber(speed, 2)} m/s.`, tone: "warn" } : {};
}

function landingRemark(event: FlightEvent, { flight, vehicle }: Flown): Remark {
  const { landing_east: east, landing_north: north, drift } = flight.summary;
  const place = east != null && north != null && drift != null && drift > 1 ? `${metres(drift)} ${compassPoint(azimuthOf(east, north))} of the pad.` : "";
  const opened = new Set(flight.events.filter((e) => e.name === "deploy").map((e) => e.detail));
  if (opened.size === 0) return { remark: ["No parachute is open.", place].filter(Boolean).join(" "), tone: "danger" };
  const sinking = Math.abs(readAt(flight, "vertical_speed", event.time));
  if (sinking <= GENTLE) return { remark: place };
  const canopy = vehicle.stages.flatMap((s) => s.parts).filter((p): p is Parachute => p.type === "parachute" && opened.has(p.name)).sort((a, b) => b.diameter - a.diameter)[0];
  const advice = canopy ? ` ${metres(Number(((canopy.diameter * sinking) / AIM).toPrecision(2)))} of canopy instead of ${metres(canopy.diameter)} would bring it to ${AIM}.` : "";
  return { remark: `${place} Sinks at ${formatNumber(sinking, 2)} m/s, where 4 to ${GENTLE} are usual.${advice}`.trim(), tone: sinking > HARD ? "danger" : "warn" };
}
