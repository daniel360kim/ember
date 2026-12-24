import { expect, test } from "vitest";
import type { BurnFacts, ControllerSpec, LoopAnalysis, LoopSweep, PhaseBudget } from "../api/types";
import { MARGINS, shortfall } from "./margins";
import { unstableSpans, verdictOf } from "./stability";

const PID = { type: "pid", kp: 0.8, ki: 0.1, kd: 0.15, integral_limit_deg: 2, schedule: "none" } as ControllerSpec;
const N = 33;
const time = Array.from({ length: N }, (_, i) => 0.2 + 0.1 * i);
const burn: BurnFacts = {
  time, thrust: time.map((_, i) => (i === 2 ? 25 : 14)), speed: time.map((t) => 10 * t), altitude: time.map((t) => 5 * t * t),
  authority: time.map((_, i) => (i === 2 ? 180 : 100)), tipping: time.map((t) => 5 * t * t),
};
const phase: PhaseBudget = { frequency: 14, margin: 12, controller: 66, servo: -42, delay: -9, sampling: -4, airframe: 1 };

/** A burn in which the gains may rise and fall by these many dB, with other margins to match. */
function analysis(up: (i: number) => number, down: (i: number) => number, more: Partial<LoopAnalysis> = {}, steers: (i: number) => boolean = () => true): LoopAnalysis {
  const all = <T,>(f: (i: number) => T) => time.map((_, i) => f(i));
  const stable = (i: number) => steers(i) && up(i) > 0 && down(i) > 0;
  const margin = (f: (i: number) => number) => all((i) => (stable(i) ? f(i) : null));
  const least = (i: number) => Math.min(up(i), down(i));
  const sweep: LoopSweep = {
    time, steers: all(steers), stable: all(stable), gain_margin_db: margin(up), gain_reduction_db: margin(down), phase_margin_deg: margin((i) => 6 * least(i)), crossover: margin(() => 14),
    delay_margin: margin((i) => 0.004 * least(i)), disc_margin: margin((i) => 0.1 * least(i)), growth_rate: all((i) => (stable(i) ? -0.5 : 1)),
    least_gain: all((i) => 10 ** (-down(i) / 20)), most_gain: all((i) => 10 ** (up(i) / 20)),
  };
  return { time: 1, worst: 1, stable: sweep.stable.every(Boolean), growth: 1, sweep, burn, frequency: [], gain_db: [], phase_deg: [], open_loop_poles: [], closed_loop_poles: [], step_time: [], step_tilt: [], step_nozzle: [], phase, ...more };
}

test("room on both sides needs no advice", () => {
  const { tone, title, remedy } = verdictOf(analysis(() => 8, () => 9), PID);
  expect([tone, title, remedy]).toEqual(["ok", "Stable through the whole burn, with room to spare", undefined]);
});

test("gains that are too high are brought to the middle", () => {
  const { tone, text, remedy } = verdictOf(analysis(() => 2, () => 8), PID);
  expect(tone).toBe("warn");
  expect(text).toContain("The lag of the servo is what limits it");
  expect(remedy!.label).toBe("Multiply the gains by 0.71"); // 3 dB down leaves 5 on both sides
  expect(remedy!.apply(PID)).toMatchObject({ kp: 0.568, ki: 0.071, kd: 0.106 });
});

test("gains that are nearly too low are measured against the air", () => {
  const { text } = verdictOf(analysis(() => 12, (i) => (i === N - 1 ? 2 : 9)), PID);
  expect(text).toBe("Least to spare at burnout: the gains may fall by 21 %. At 34 m/s it takes 0.58° of nozzle to hold each degree of tilt against the air."); // 5 * 3.4^2 against 100
});

test("a brief loss of stability at the thrust peak is no disaster, and following the thrust ends it", () => {
  const peak = (i: number) => i === 2;
  const { tone, title, text, remedy } = verdictOf(analysis((i) => (peak(i) ? -0.8 : 4), (i) => (peak(i) ? 30 : 4), { growth: 1.06 }), PID);
  expect([tone, title]).toEqual(["warn", "Unstable for 0.1 s at the thrust peak"]);
  expect(text).toContain("a flight survives it");
  expect(text).toContain("servo and delay allow 91 % of them");
  expect(remedy!.label).toBe("Let the gains follow the thrust");
  expect(remedy!.apply(PID)).toMatchObject({ kp: 0.8, schedule: "authority" });
});

test("a rocket that the air turns over is lost", () => {
  const { tone, title, text } = verdictOf(analysis(() => 9, (i) => 14 - i, { growth: 900 }), PID);
  expect([tone, title]).toEqual(["danger", "Unstable from 1.6 s to burnout"]);
  expect(text).toContain("the rocket turns over");
  expect(text).toMatch(/too low.*at least 7.9 times/);
});

test("a policy has no gains to change, and small tilts are not all there is to it", () => {
  const { tone, text, caveat, remedy } = verdictOf(analysis(() => -3.7, () => 30, { growth: 3 }), { type: "policy", checkpoint: "some-run" });
  expect([tone, remedy]).toEqual(["warn", undefined]);
  expect(text).toMatch(/It answers a tilt too strongly: servo and delay allow 65 % of that\.$/);
  expect(caveat).toMatch(/may still hold the rocket/);
});

test("instants without steering do not count", () => {
  const late = (i: number) => i >= 3;
  const firmware = { type: "firmware", source: null, kp: 0.8, ki: 0.1, kd: 0.15 } as ControllerSpec;
  expect(verdictOf(analysis(() => 8, () => 9, {}, late), firmware).tone).toBe("ok");
  expect(verdictOf(analysis(() => 8, () => 9, {}, () => false), firmware).title).toBe("This controller does not move the nozzle");
});

test("spans join instants that follow each other", () => {
  const { sweep } = analysis((i) => ([1, 2, 5].includes(i) ? -1 : 5), () => 5);
  expect(unstableSpans(sweep)).toEqual([[1, 2], [5, 5]]);
});

test("an unstable loop shows what it lacks, and only that", () => {
  const lacks = (loop: LoopAnalysis) => Object.fromEntries(Object.values(MARGINS).map((m) => [m.id, shortfall(loop, m, 0)]));
  const strong = lacks(analysis(() => -0.8, () => 30, { phase: { ...phase, margin: -3.5 } }));
  expect(strong.up).toBeCloseTo(-0.8);
  expect([strong.down, strong.phase, strong.disc]).toEqual([expect.closeTo(30), -3.5, 0]);
  expect(strong.delay).toBeCloseTo((-3.5 * Math.PI) / 180 / 14);
  // The phase margin of a loop that is too weak is that of a slow drift, and a delay made up for it would be of seconds.
  const weak = lacks(analysis(() => 8, () => -1.7, { phase: { ...phase, frequency: 0.4, margin: -34 } }));
  expect(weak.down).toBeCloseTo(-1.7);
  expect([weak.phase, weak.delay]).toEqual([NaN, NaN]);
  expect(lacks(analysis(() => 8, () => 9))).toEqual({ up: null, down: null, phase: null, delay: null, disc: null });
});
