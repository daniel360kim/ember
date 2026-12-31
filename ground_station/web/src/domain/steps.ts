import { numberText, rangeProblem } from "@studio/ui/number";
import { clean, parseQuantity, unitLabel, type UnitMeta } from "@studio/lib/units";

export interface Limits {
  min: number;
  max: number;
  /** Only whole numbers. */
  integer?: boolean;
}

/** Digits behind the point that a step needs: 0.1 needs one. */
export function decimalsOf(step: number): number {
  let decimals = 0;
  while (decimals < 6 && Math.abs(step * 10 ** decimals - Math.round(step * 10 ** decimals)) > 1e-9) decimals++;
  return decimals;
}

/** Digits with which a value is shown in full, at least `least`. Beyond the third there is only the noise of a conversion. */
export function decimalsShown(value: number, least: number): number {
  let decimals = least;
  while (decimals < 3 && Math.abs(value - Number(value.toFixed(decimals))) > 5e-4) decimals++;
  return decimals;
}

export interface Move {
  value: number;
  /** Set when a limit was in the way. */
  message: string | null;
}

/** One step from a value. A step that would go too far ends at the limit, and says so. */
export function stepped(value: number, step: number, { min, max }: Limits, unit: UnitMeta): Move {
  const next = clean(value + step);
  const limit = next > max ? max : next < min ? min : null;
  if (limit === null) return { value: next, message: null };
  // A value that is outside already may come back, but not go further away.
  if ((step > 0 && value > max) || (step < 0 && value < min)) return { value, message: limitText(limit, unit) };
  return { value: limit, message: limitText(limit, unit) };
}

const limitText = (limit: number, unit: UnitMeta): string => `The limit is ${withUnit(limit, unit)}`;

export function withUnit(value: number, unit: UnitMeta): string {
  const label = unitLabel(unit.unit ?? "");
  return `${numberText(value, unit, 6)}${label && label !== "°" ? " " : ""}${label}`;
}

/** Reads what was typed. Either a value that can be used, or why not. */
export function readTyped(text: string, limits: Limits, unit: UnitMeta): { value: number; problem: null } | { value: null; problem: string } {
  const value = parseQuantity(text, unit);
  if (value === null) return { value: null, problem: text.trim() ? "Not a number" : "Type a number" };
  const problem = rangeProblem(value, limits, unit);
  return problem ? { value: null, problem } : { value, problem: null };
}
