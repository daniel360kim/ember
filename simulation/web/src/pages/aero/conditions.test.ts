import { expect, test } from "vitest";
import type { AeroSolution } from "../../api/types";
import { conditionName, conditionsOf, failuresByReason, latestCondition, neighbour, solutionAt, withoutStart } from "./conditions";
import { DEG } from "./curves";

const solved = (n: number, mach: number, alpha: number, phi = 0) => ({ n, mach, alpha: alpha / DEG, phi: phi / DEG }) as AeroSolution;

test("the table holds what was asked for and what was solved besides", () => {
  const solutions = [solved(0, 0.3, 4), solved(1, 0.3, 45)];
  const table = conditionsOf({ machs: [0.6, 0.3], alphas_deg: [0, 4], phis_deg: [0], solutions });
  expect(table).toEqual({ machs: [0.3, 0.6], alphas: [0, 4, 45], phis: [0] });
  expect(solutionAt(solutions, 0.3, 4, 0)?.n).toBe(0);
  expect(solutionAt(solutions, 0.6, 4, 0)).toBeNull();
  expect(solutionAt([...solutions, solved(5, 0.3, 4)], 0.3, 4, 0)?.n).toBe(5);
  expect(solutionAt(solutions, 0.3, 4, 45)).toBeNull();
  expect(solutionAt([solved(7, 0.3, 0)], 0.3, 0, 45)?.n).toBe(7); // straight flight is the same at every roll angle
});

test("arrow keys move between solutions and skip what is not solved", () => {
  const solutions = [solved(0, 0.3, 0), solved(1, 0.3, 8), solved(2, 0.6, 0), solved(3, 0.3, 4, 45)];
  const table = conditionsOf({ machs: [0.3, 0.6], alphas_deg: [0, 4, 8], phis_deg: [0, 45], solutions });
  const go = (from: number, key: string, phi = 0) => neighbour(table, solutions, solutions[from]!, phi, key)?.n;
  expect(go(0, "ArrowRight")).toBe(1);
  expect(go(0, "ArrowDown")).toBe(2);
  expect(go(1, "ArrowDown")).toBeUndefined();
  expect(go(0, "ArrowLeft")).toBeUndefined();
  expect(go(0, "ArrowRight", 45)).toBe(3); // every roll angle has a table of its own
  expect(go(3, "ArrowLeft", 45)).toBe(0); // which straight flight is in all the same
  expect(go(3, "ArrowRight", 45)).toBeUndefined();
  expect(go(0, "Enter")).toBeUndefined();
});

test("a condition is named with its roll angle where that makes a difference", () => {
  expect(conditionName(solved(0, 0.3, 4))).toBe("Mach 0.3, 4°");
  expect(conditionName(solved(0, 0.3, 4, 45))).toBe("Mach 0.3, 4°, rolled 45°");
  expect(conditionName(solved(0, 0.3, 0, 45))).toBe("Mach 0.3, 0°");
});

test("what could not be solved is told once for every reason", () => {
  const lost = (mach: number, error: string) => ({ mach, alpha: 4 / DEG, phi: 0, error });
  expect(failuresByReason([lost(0.8, "diverged"), lost(1.2, "no memory"), lost(1.6, "diverged")])).toEqual([
    { reason: "diverged", where: "2 conditions" },
    { reason: "no memory", where: "Mach 1.2, 4°" },
  ]);
});

test("the convergence of the condition at work starts with it", () => {
  const rows = [10, 20, 30, 40, 50].map((iteration) => ({ iteration, condition: iteration > 30 ? "second" : "first", cn: iteration / 10 }));
  expect(latestCondition(rows)).toEqual([{ iteration: 10, condition: "second", cn: 4 }, { iteration: 20, condition: "second", cn: 5 }]);
  expect(latestCondition(rows.slice(0, 3))).toEqual(rows.slice(0, 3));
  expect(latestCondition([])).toEqual([]);
});

test("the forces of the first steps do not set the scale", () => {
  const rows = Array.from({ length: 10 }, (_, i) => ({ iteration: i, residual: 1 / (i + 1), ca: i < 2 ? 20 : 0.3 }));
  const shown = withoutStart(rows);
  expect(shown).toHaveLength(10);
  expect(shown[1]).toEqual({ iteration: 1, residual: 0.5 });
  expect(Math.max(...shown.map((row) => Number(row.ca ?? 0)))).toBe(0.3);
});
