import type { AeroRun, AeroSolution } from "../../api/types";
import { DEG, distinct } from "./curves";

/** The conditions of a run as a table: Mach numbers down, angles of attack across, one table per roll angle. Degrees. */
export interface Conditions {
  machs: number[];
  alphas: number[];
  phis: number[];
}

type Asked = Pick<AeroRun, "machs" | "alphas_deg" | "phis_deg" | "solutions">;

/** Those asked for, and any others that were solved. */
export function conditionsOf({ machs = [], alphas_deg = [], phis_deg = [], solutions }: Asked): Conditions {
  return {
    machs: distinct([...machs, ...solutions.map((s) => s.mach)], 3),
    alphas: distinct([...alphas_deg, ...solutions.map((s) => s.alpha * DEG)], 2),
    phis: distinct([...phis_deg, ...solutions.map((s) => s.phi * DEG)], 1),
  };
}

/** The solution at a condition of the table; a later one replaces an earlier one. */
export const solutionAt = (solutions: readonly AeroSolution[], mach: number, alpha: number, phi: number): AeroSolution | null =>
  solutions.findLast((s) => Math.abs(s.mach - mach) < 6e-4 && Math.abs(s.alpha * DEG - alpha) < 6e-3 && Math.abs(s.phi * DEG - phi) < 0.06) ?? null;

/** Where the arrow keys lead from a cell, over those without a solution. */
export function neighbour({ machs, alphas }: Conditions, solutions: readonly AeroSolution[], from: AeroSolution, key: string): AeroSolution | null {
  const phi = from.phi * DEG;
  const at = (values: number[], value: number, tolerance: number) => values.findIndex((v) => Math.abs(v - value) < tolerance);
  let [row, column] = [at(machs, from.mach, 6e-4), at(alphas, from.alpha * DEG, 6e-3)];
  const [down, right] = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[key] ?? [0, 0];
  if (!down && !right) return null;
  while (true) {
    row += down!;
    column += right!;
    const [mach, alpha] = [machs[row], alphas[column]];
    if (mach === undefined || alpha === undefined) return null;
    const found = solutionAt(solutions, mach, alpha, phi);
    if (found) return found;
  }
}

/**
 * Rows of a job that solves one condition after another, cut where the iterations start again.
 * The last part belongs to the condition being solved.
 */
export function splitRestarts<Row extends Record<string, unknown>>(rows: readonly Row[]): Row[][] {
  const parts: Row[][] = [];
  let before = -Infinity;
  for (const row of rows) {
    const iteration = typeof row.iteration === "number" ? row.iteration : Infinity;
    if (parts.length === 0 || iteration <= before) parts.push([]);
    parts.at(-1)!.push(row);
    if (iteration < Infinity) before = iteration;
  }
  return parts;
}
