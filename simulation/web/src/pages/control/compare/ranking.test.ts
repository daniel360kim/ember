import { expect, test } from "vitest";
import type { Comparison, Contender, Pair } from "./comparison";
import { against, bestIn, cumulative, headline, ranked } from "./ranking";

const contender = (name: string, rate: number, tilt: number): Contender => ({
  name, controller: { type: "none" }, estimator: "mahony", held: { count: 200 * rate, rate, interval: [rate - 0.03, Math.min(1, rate + 0.01)] }, outcomes: {},
  numbers: { tilt_rms_deg: { p50: tilt } }, tilt: {}, influences: {}, causes: null,
});
const pair = (first: string, second: string, only_first: number, only_second: number, p_value: number, tilt: [number, number, number]): Pair => ({
  first, second, both: 190, only_first, only_second, neither: 0, p_value, differences: { tilt_rms_deg: { mean: tilt[0], interval: [tilt[1], tilt[2]], first_better: 0.1 } },
});
const comparison = (contenders: Contender[], pairs: Pair[]): Comparison => ({ flights: 200, measures: {}, contenders, pairs, results: {}, parameters: [] });

test("flights held come first, then the tilt, and colours stay with the order of entry", () => {
  const all = ranked(comparison([contender("PID", 0.98, 2.7), contender("LQR", 1, 1.6), contender("slow", 1, 2.8)], []));
  expect(all.map((r) => r.contender.name)).toEqual(["LQR", "slow", "PID"]);
  expect(new Set(all.map((r) => r.color)).size).toBe(3);
  expect(all[2]!.color).toBe(ranked(comparison([contender("PID", 0.98, 2.7)], []))[0]!.color);
});

test("a pair reads the same from both sides", () => {
  const pairs = [pair("PID", "LQR", 1, 5, 0.2, [2, 1.5, 2.5])];
  const [lqr] = against(pairs, "LQR");
  expect(lqr).toMatchObject({ other: "PID", onlyThis: 5, onlyOther: 1 });
  expect(lqr!.difference("tilt_rms_deg")).toEqual({ mean: -2, low: -2.5, high: -1.5, betterShare: 0.9 });
  expect(lqr!.difference("apogee")).toBeNull();
});

test("the headline does not call chance a victory", () => {
  const two = [contender("PID", 0.98, 2.7), contender("LQR", 1, 1.6)];
  expect(headline(comparison(two, [pair("PID", "LQR", 0, 4, 0.125, [2.7, 2.1, 3.3])]))).toMatchObject({ sure: true, title: "LQR is the best" });
  expect(headline(comparison(two, [pair("PID", "LQR", 0, 4, 0.125, [0.1, -0.2, 0.4])]))).toMatchObject({ sure: false, title: "LQR and PID are about equal" });
  expect(headline(comparison(two, [pair("PID", "LQR", 0, 40, 1e-9, [0.1, -0.2, 0.4])])).text).toContain("40 more flights of 200 than PID");
  // Holding one more flight by luck does not make up for more tilt in all others.
  const calmer = headline(comparison(two, [pair("PID", "LQR", 0, 1, 1, [-0.5, -0.7, -0.3])]));
  expect(calmer).toMatchObject({ sure: true, title: "PID is calmer than LQR" });
  expect(calmer.text).toBe("LQR holds 1 more flight, which could be chance. Where both hold, PID tilts 0.5° less.");
});

test("rockets that shall lean are compared by the error of their attitude, not by a tilt", () => {
  const off = (name: string, value: number): Contender => ({ ...contender(name, 1, 0), numbers: { error_rms_deg: { p50: value } } });
  const difference = { error_rms_deg: { mean: 1.1, interval: [0.9, 1.3] as [number, number], first_better: 0.1 } };
  const leaning = { ...comparison([off("PID", 2.7), off("LQR", 1.6)], [{ ...pair("PID", "LQR", 0, 0, 1, [0, 0, 0]), differences: difference }]), measures: { error_rms_deg: { label: "RMS attitude error", unit: "deg", better: -1 as const } } };
  expect(ranked(leaning).map((r) => r.contender.name)).toEqual(["LQR", "PID"]);
  expect(headline(leaning)).toEqual({ sure: true, title: "LQR is the best", text: "It holds as many flights as PID, and is 1.1° closer to its reference where both hold." });
});

test("only a lead that can be seen is marked", () => {
  const measure = { label: "", unit: "deg", better: -1 as const };
  expect(bestIn(comparison([contender("a", 1, 2), contender("b", 1, 1.6)], []), "tilt_rms_deg", measure)).toEqual(new Set(["b"]));
  expect(bestIn(comparison([contender("a", 1, 1.601), contender("b", 1, 1.6)], []), "tilt_rms_deg", measure).size).toBe(0);
});

test("flights without a number keep a curve below one", () => {
  expect(cumulative([3, null, 1, 2], 5)).toEqual({ x: [0, 1, 2, 3, 5], y: [0, 0.25, 0.5, 0.75, 0.75] });
  expect(cumulative([3, 1], 2)).toEqual({ x: [0, 1, 3], y: [0, 0.5, 1] });
});
