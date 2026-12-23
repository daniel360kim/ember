import type { Flight } from "../../../state/flights";
import type { FlightFacts } from "./facts";

/** Seconds that a coast and a descent take at most when watched. */
const COAST = 6;
const DESCENT = 9;
/** Slow motion while the motor burns. */
const BURN = 0.4;

/**
 * Playback speed that suits each part of a flight: slow while the motor burns, normal around the
 * events that follow, and fast where nothing happens for minutes.
 */
export function paceOf(flight: Flight, { burnout, apogee }: FlightFacts): (time: number) => number {
  const top = apogee ?? flight.duration;
  const burning = burnout ?? 0;
  const opened = flight.events.filter((e) => e.name === "deploy").map((e) => e.time);
  const quick = (duration: number, watched: number) => Math.max(1, duration / watched);
  const [coast, descent] = [quick(top - burning, COAST), quick(flight.duration - top, DESCENT)];
  return (time) => {
    if (time < burning) return BURN;
    if (time < burning + 1 || flight.duration - time < 2 || opened.some((t) => time > t - 0.5 && time < t + 2.5)) return 1;
    return time < top ? coast : descent;
  };
}
