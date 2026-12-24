import type { AeroRun, AeroSolution, MetricsRow } from "../../api/types";
import { formatNumber, plural } from "../../lib/format";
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

/** Below this angle of attack, in degrees, a rocket flies straight, and its roll angle makes no difference. */
const STRAIGHT = 6e-3;

export const isStraight = ({ alpha }: Pick<AeroSolution, "alpha">): boolean => alpha * DEG < STRAIGHT;

/** "Mach 0.3, 4°", and the roll angle of the crossflow where it makes a difference. */
export function conditionName({ mach, alpha, phi }: Pick<AeroSolution, "mach" | "alpha" | "phi">): string {
  const rolled = !isStraight({ alpha }) && Math.abs(phi * DEG) >= 0.06;
  return `Mach ${formatNumber(mach)}, ${formatNumber(alpha * DEG, 3)}°${rolled ? `, rolled ${formatNumber(phi * DEG, 3)}°` : ""}`;
}

/** The solution at a condition of the table; a later one replaces an earlier one. */
export const solutionAt = (solutions: readonly AeroSolution[], mach: number, alpha: number, phi: number): AeroSolution | null =>
  solutions.findLast((s) => Math.abs(s.mach - mach) < 6e-4 && Math.abs(s.alpha * DEG - alpha) < STRAIGHT && (isStraight(s) || Math.abs(s.phi * DEG - phi) < 0.06)) ?? null;

/** Where the arrow keys lead from a cell of the table for a roll angle, over those without a solution. */
export function neighbour({ machs, alphas }: Conditions, solutions: readonly AeroSolution[], from: AeroSolution, phi: number, key: string): AeroSolution | null {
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

/** What could not be solved, by reason: "Mach 1.6, 4°", or how many conditions if there are several. */
export function failuresByReason(failures: AeroRun["failures"]): { reason: string; where: string }[] {
  const reasons = new Map<string, AeroRun["failures"]>();
  for (const failure of failures) reasons.set(failure.error, [...(reasons.get(failure.error) ?? []), failure]);
  return [...reasons].map(([reason, all]) => ({ reason, where: all.length > 1 ? plural(all.length, "condition") : conditionName(all[0]!) }));
}

/** The same rows without the forces of the first fifth, which are many times the final ones and would flatten the curves. */
export const withoutStart = (rows: readonly MetricsRow[]): MetricsRow[] =>
  rows.map((row, i) => (i < rows.length / 5 ? { iteration: row.iteration!, residual: row.residual! } : row));

/** Rows of the condition that is being solved. The iterations of a run count on from one condition to the next; here they start with it. */
export function latestCondition(rows: readonly MetricsRow[]): MetricsRow[] {
  const first = rows.findIndex((row) => row.condition === rows.at(-1)!.condition);
  const before = first > 0 ? Number(rows[first - 1]!.iteration) : 0;
  return first < 0 ? [] : rows.slice(first).map((row) => ({ ...row, iteration: Number(row.iteration) - before }));
}
