import type { Gains } from "@/api/types";

/** What the firmware does with the gains: control/pid.cpp and control/pid_controller.cpp. Angles in deg. */

const DEGREES = 180 / Math.PI;

/** `kDefaultILimitDeg`: ki never adds more than this. */
export const INTEGRAL_LIMIT = 2;

/** The controller works with the sine of the tilt, as an angle. Up to 20° that is the tilt itself, within 0.4°. */
const measured = (tilt: number): number => DEGREES * Math.sin(tilt / DEGREES);

/**
 * How far the nozzle is turned against a tilt. `rate` is how fast the rocket leans further, in deg/s; negative when it comes
 * back. What ki adds is left out, because it depends on the time before.
 */
export function nozzleAngle({ kp, kd }: Gains, tilt: number, rate: number, limit: number): number {
  const wanted = kp * measured(tilt) + kd * rate * Math.cos(tilt / DEGREES);
  return Math.min(Math.max(wanted, -limit), limit);
}

/** From which tilt on the nozzle is at its limit when the rocket does not turn; null when it never is. */
export function tiltAtLimit(kp: number, limit: number): number | null {
  const sine = limit / (kp * DEGREES);
  return sine <= 1 ? DEGREES * Math.asin(sine) : null;
}

/** At which turn rate the nozzle is at its limit when the rocket is upright; null when it never is. */
export const rateAtLimit = (kd: number, limit: number): number | null => (kd > 0 ? limit / kd : null);

/** Seconds until ki has added all that it may, while the tilt stays as it is; null when it adds nothing. */
export const timeToIntegral = (ki: number, tilt: number): number | null => (ki > 0 ? INTEGRAL_LIMIT / (ki * measured(tilt)) : null);

const STEP = 0.25;

/** Tilts from 0 to `most` at which to work out the curves of these gains at these rates: in steps, and exactly where a curve meets the limit. */
export function tiltsFor(curves: readonly { gains: Gains; rate: number }[], limit: number, most: number): number[] {
  const tilts = Array.from({ length: most / STEP + 1 }, (_, i) => i * STEP);
  const corners = curves.flatMap(({ gains, rate }) => {
    const free = (tilt: number) => Math.abs(nozzleAngle(gains, tilt, rate, limit)) < limit;
    return tilts.slice(1).flatMap((to) => {
      let [a, b] = [to - STEP, to];
      if (free(a) === free(b)) return [];
      for (let i = 0; i < 20; i++) {
        const middle = (a + b) / 2;
        if (free(middle) === free(a)) a = middle;
        else b = middle;
      }
      return [b];
    });
  });
  return [...new Set([...tilts, ...corners])].toSorted((a, b) => a - b);
}
