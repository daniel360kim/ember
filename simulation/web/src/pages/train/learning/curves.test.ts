import { expect, test } from "vitest";
import { MetricsTable } from "../../../state/metrics";
import { curveOf, innerPlansFor, ownSeries, plansFor, reached, referenceLimits } from "./curves";

const table = new MetricsTable([
  { wall_time: 5, iteration: 0, env_steps: 0, eval_cost: 12 },
  { wall_time: 6, iteration: 1, env_steps: 100, cost: 9, success_rate: 0.1 },
  { wall_time: 7, iteration: 2, env_steps: 200, cost: 5, success_rate: null, eval_cost: 4 },
  // Stopped and continued: the clock starts again.
  { wall_time: 2, iteration: 3, env_steps: 300, cost: 3, kl: 0.01, eval_cost: 0.9 },
  { wall_time: 3, iteration: 4, env_steps: 400, cost: 2, eval_cost: 1.2 },
]);

test("curves have the rows with a value, and time goes on after a pause", () => {
  expect(curveOf(table, "iteration", "eval_cost")).toEqual({ x: [0, 2, 3, 4], y: [12, 4, 0.9, 1.2] });
  expect(curveOf(table, "wall_time", "cost")).toEqual({ x: [6, 7, 9, 10], y: [9, 5, 3, 2] });
  expect(curveOf(table, "env_steps", "nothing")).toEqual({ x: [], y: [] });
});

test("a run is drawn as it learns and as it is tested, as far as there is anything", () => {
  const [cost, success, tilt] = plansFor(false) as [never, never, never];
  expect(ownSeries(table, cost).map((s) => s.id)).toEqual(["flown", "evaluated"]);
  expect(ownSeries(table, success).map((s) => s.id)).toEqual(["flown"]);
  expect(ownSeries(table, tilt)).toEqual([]);
});

test("when a run was as good as the PID", () => {
  expect(reached(table, "env_steps", 1)).toBe(300);
  expect(reached(table, "wall_time", 1)).toBe(9);
  expect(reached(table, "iteration", 0.5)).toBeNull();
});

test("references are there once they have flown", () => {
  const [cost] = plansFor(false) as [never];
  const flown = (value: number) => ({ cost: value, success_rate: 1, tilt_mean: 1, tilt_p95: 2, tilt_final: 1 });
  expect(referenceLimits({}, cost)).toEqual([]);
  expect(referenceLimits({ reference: { pid: flown(1), unguided: flown(12) } }, cost)).toEqual([expect.objectContaining({ y: 1, label: "PID" }), expect.objectContaining({ y: 12, label: "unguided" })]);
});

test("only curves that the algorithm has reported", () => {
  expect(innerPlansFor("ppo", table).map((p) => p.key)).toEqual(["kl"]);
  expect(innerPlansFor(undefined, table)).toEqual([]);
});
