import type { Steering } from "../../api/types";
import { formatNumber } from "../../lib/format";
import type { Tone } from "../../ui";

/** What the numbers of the server mean for the person who builds the rocket. */

const DEG = 180 / Math.PI;

/** Proportional gain needed at every airspeed, degree per degree; null where the gimbal cannot help. */
export const gainNeeded = ({ aero, gimbal }: Steering): (number | null)[] => aero.map((a, i) => (gimbal[i]! > 0 ? Math.max(0, a / gimbal[i]!) : null));

/** Largest angle of attack that full deflection balances at every airspeed, deg; null where it balances any. */
export const angleHeld = (steering: Steering, limitDeg: number): (number | null)[] =>
  gainNeeded(steering).map((gain) => (gain !== null && gain > limitDeg / 90 ? limitDeg / gain : null));

/** Angle of attack in a side wind, deg. */
export const windAngle = (speed: readonly number[], wind: number): number[] => speed.map((v) => Math.atan2(wind, v) * DEG);

/** Airspeed above which a side wind tilts the flow more than the gimbal can hold; null when it never does in the range shown. */
export function windLimit(steering: Steering, limitDeg: number, wind: number): number | null {
  const held = angleHeld(steering, limitDeg);
  const angle = windAngle(steering.speed, wind);
  const spare = held.map((h, i) => (h ?? 90) - angle[i]!);
  for (let i = 1; i < spare.length; i++) {
    if (spare[i]! < 0 && spare[i - 1]! >= 0) {
      const [v0, v1] = [steering.speed[i - 1]!, steering.speed[i]!];
      return v0 + ((v1 - v0) * spare[i - 1]!) / (spare[i - 1]! - spare[i]!);
    }
  }
  return null;
}

/** Side wind at the end of the burn that the gimbal can just hold, m/s. */
export const gustHeld = ({ top_speed: speed, max_incidence_deg: angle }: Steering): number | null =>
  speed === null || angle === null || angle >= 90 ? null : speed * Math.tan(angle / DEG);

export interface Verdict {
  tone: Tone;
  title: string;
  /** The numbers at burnout in a sentence. */
  figures?: string;
  /** What to know or to change. */
  advice?: string;
}

/** Angles of attack that a gimbal should be able to hold when the motor burns out: about what a breeze makes of it. */
const COMFORTABLE = 6;
const LEAST = 2;
const REMEDY = "Mass closer to the nose, a pivot closer to the tail, more thrust or a shorter burn would help.";

export function verdict(steering: Steering): Verdict {
  const { gimbal, min_gain: gain, top_speed: top, balance_speed: balance, max_incidence_deg: angle } = steering;
  if (Math.max(...gimbal) <= 0) {
    return { tone: "danger", title: "The gimbal turns the rocket the wrong way", advice: "Its pivot lies ahead of the centre of gravity. Move the pivot towards the tail, or mass towards the nose." };
  }
  if (gain === 0) return { tone: "ok", title: "The rocket is stable by itself", advice: "The air turns it back into the wind, so the gimbal only has to steer." };
  if (top === null || gain === null) {
    const text = balance === null ? "" : ` Up to ${formatNumber(balance, 3)} m/s, one degree of gimbal outweighs one degree of angle of attack.`;
    return { tone: "neutral", title: "This motor is not lit on the pad", advice: `How fast the rocket is by then takes a simulated flight to find out.${text}` };
  }
  const speed = `${formatNumber(top, 3)} m/s`;
  const need = `the controller needs a proportional gain above ${formatNumber(gain, 2)}`;
  const held = angle === null ? "" : `, and full deflection balances the air up to ${formatNumber(Math.min(angle, 90), 2)}° angle of attack`;
  const figures = `At ${speed}, when the motor burns out, ${need}${held}.`;
  if (angle !== null && angle < LEAST) return { tone: "danger", title: "The gimbal cannot hold this rocket until burnout", figures, advice: REMEDY };
  if (angle !== null && angle < COMFORTABLE) return { tone: "warn", title: "The gimbal has little to spare at burnout", figures, advice: REMEDY };
  return { tone: "ok", title: "The gimbal can hold the rocket until burnout", figures };
}
