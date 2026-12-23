import { expect, test } from "vitest";
import type { AeroSolution } from "../../api/types";
import { conditionsOf, neighbour, solutionAt, splitRestarts } from "./conditions";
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
});

test("arrow keys move between solutions and skip what is not solved", () => {
  const solutions = [solved(0, 0.3, 0), solved(1, 0.3, 8), solved(2, 0.6, 0), solved(3, 0.3, 0, 45)];
  const table = conditionsOf({ machs: [0.3, 0.6], alphas_deg: [0, 4, 8], phis_deg: [0, 45], solutions });
  const go = (from: number, key: string) => neighbour(table, solutions, solutions[from]!, key)?.n;
  expect(go(0, "ArrowRight")).toBe(1);
  expect(go(0, "ArrowDown")).toBe(2);
  expect(go(1, "ArrowDown")).toBeUndefined();
  expect(go(0, "ArrowLeft")).toBeUndefined();
  expect(go(3, "ArrowRight")).toBeUndefined(); // another roll angle has its own table
  expect(go(0, "Enter")).toBeUndefined();
});

test("a new condition begins where the iterations start again", () => {
  const rows = [0, 10, 20, 0, 10, 0].map((iteration, i) => ({ iteration, i }));
  expect(splitRestarts(rows).map((part) => part.map((r) => r.i))).toEqual([[0, 1, 2], [3, 4], [5]]);
  expect(splitRestarts([{ loss: 1 }, { loss: 2 }])).toHaveLength(1);
  expect(splitRestarts([])).toEqual([]);
});
