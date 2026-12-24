import type { FlightRow, Outcome } from "../../../api/types";
import { formatNumber, plural } from "../../../lib/format";
import type { Tone } from "../../../ui";
import { GENTLE } from "../../fly/replay/facts";

/** When the flight computer lets the parachute go, over many flights. */

export interface Release {
  /** Number of the flight; 0 is the nominal one. */
  n: number;
  /** s from the top until the order, negative before it. NaN if there was none, or nothing that waited for it. */
  delay: number;
  /** The order comes as soon as the motor is out, on the way up. */
  atBurnout: boolean;
  /** m/s, when the parachute opens. */
  speed: number;
  outcome: Outcome;
  /** It has a time history. */
  saved: boolean;
}

const numberIn = (row: Record<string, unknown>, name: string): number => (typeof row[name] === "number" ? row[name] : NaN);

/** s after the burnout, of which the flight computer needs some to notice it. */
const SOON = 0.5;

/** The mechanism takes some time as well. Where that varies between the flights it is among their parameters. */
export function releasesOf(rows: readonly FlightRow[], saved: readonly number[]): Release[] {
  const kept = new Set(saved);
  return rows.map((row, n) => {
    const delay = numberIn(row, "deployment_delay") - (numberIn(row.parameters, "deploy_delay") || 0);
    const coasted = numberIn(row, "apogee_time") + delay - numberIn(row, "burnout_time");
    return { n, delay, atBurnout: delay < 0 && coasted < SOON, speed: numberIn(row, "deployment_speed"), outcome: row.outcome, saved: kept.has(n) };
  });
}

export interface Summary {
  count: number;
  /** Flights without a release, those with one before the top or even at burnout, and those in which the parachute opens faster than GENTLE. */
  never: number;
  early: number;
  atBurnout: number;
  fast: number;
  /** Flights that had fallen over before the motor was out. */
  lost: number;
  /** s after the top. Null without a release. */
  delay: { min: number; max: number } | null;
  /** m/s */
  fastest: number;
}

export function summaryOf(releases: readonly Release[]): Summary {
  const delays = releases.map((r) => r.delay).filter(Number.isFinite);
  return {
    count: releases.length, never: releases.length - delays.length, early: delays.filter((d) => d < 0).length, atBurnout: releases.filter((r) => r.atBurnout).length, fast: releases.filter((r) => r.speed > GENTLE).length,
    lost: releases.filter((r) => r.outcome === "lost_control").length,
    delay: delays.length > 0 ? { min: Math.min(...delays), max: Math.max(...delays) } : null,
    fastest: Math.max(0, ...releases.map((r) => r.speed).filter(Number.isFinite)),
  };
}

/** What that means, the worst first. */
export function verdictOf({ count, never, early, atBurnout, fast, lost, fastest }: Summary): { tone: Tone; title: string; text: string } {
  const all = plural(count, "flight");
  const speed = `${formatNumber(fastest, 2)} m/s`;
  const fallen = lost > 0 ? ` In ${lost} the rocket had fallen over before the motor was out, and nobody can tell what a flight computer makes of that.` : "";
  if (never > 0) return { tone: "danger", title: `The parachute stays stowed in ${never} of ${all}`, text: `The flight computer never came to the state in which it releases it.${fallen}` };
  if (fast > 0) {
    const hasty = atBurnout > 0 ? ` In ${atBurnout === count ? "all of them" : plural(atBurnout, "flight")} the flight computer believes to be past the top as soon as the motor is out.` : "";
    return { tone: "danger", title: `The parachute opens too fast in ${fast} of ${all}`, text: `At up to ${speed}, where a thin canopy may tear from ${GENTLE} m/s on.${hasty}${fallen}` };
  }
  return { tone: "ok", title: `The parachute opens gently in all ${all}`, text: `At no more than ${speed}${early > 0 ? `, although the order comes before the top in ${early} of them` : ""}.${fallen}` };
}

/** Those worth a look first: without a release, then the fastest. */
export const worstFirst = (releases: readonly Release[]): Release[] => [...releases].sort((a, b) => (Number.isFinite(b.speed) ? b.speed : Infinity) - (Number.isFinite(a.speed) ? a.speed : Infinity) || a.n - b.n);
