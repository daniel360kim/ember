import { clean, displayUnit, unitLabel, type UnitMeta } from "../lib/units";

/** Allowed values, in stored units. */
export interface Range {
  min?: number;
  max?: number;
  /** The bound itself is not allowed. */
  minExclusive?: boolean;
  maxExclusive?: boolean;
  integer?: boolean;
}

/** Text of a stored value in its display unit, without a unit. */
export function numberText(value: number | null | undefined, meta: UnitMeta, digits: number): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "";
  const shown = value * displayUnit(meta).scale;
  const size = Math.abs(shown);
  if (size !== 0 && (size < 1e-4 || size >= 1e9)) return String(Number(shown.toPrecision(digits)).toExponential());
  // Digits count from the first one, but never cut the integer part.
  return String(Number(shown.toPrecision(Math.max(digits, size >= 1 ? Math.floor(Math.log10(size)) + 1 : 1))));
}

/** Why a value is refused, or null when it is fine. */
export function rangeProblem(value: number, range: Range, meta: UnitMeta = {}): string | null {
  const { unit } = displayUnit(meta);
  const bound = (v: number) => `${numberText(v, meta, 6)}${unit && unitLabel(unit) !== "°" ? " " : ""}${unitLabel(unit)}`;
  if (range.integer && !Number.isInteger(value)) return "Must be a whole number";
  if (range.min !== undefined && (range.minExclusive ? value <= range.min : value < range.min)) {
    return `Must be ${range.minExclusive ? "more than" : "at least"} ${bound(range.min)}`;
  }
  if (range.max !== undefined && (range.maxExclusive ? value >= range.max : value > range.max)) {
    return `Must be ${range.maxExclusive ? "less than" : "at most"} ${bound(range.max)}`;
  }
  return null;
}

/** A useful increment for a value in display units: one in its second significant digit. */
export function stepFor(shown: number, range: Range = {}, scale = 1): number {
  if (shown !== 0) {
    const step = 10 ** (Math.floor(Math.log10(Math.abs(shown))) - 1);
    return range.integer ? Math.max(1, step) : step;
  }
  if (range.integer) return 1;
  if (range.min !== undefined && range.max !== undefined) return 10 ** Math.floor(Math.log10(((range.max - range.min) * scale) / 50));
  return scale === 1 ? 0.1 : 1;
}

/** Moves a stored value by whole steps (in display units) and stays inside the range. */
export function nudge(value: number, steps: number, step: number, range: Range, meta: UnitMeta): number {
  const { scale } = displayUnit(meta);
  let next = clean((value * scale + steps * step) / scale);
  if (range.integer) next = Math.round(next);
  const margin = range.integer ? 1 : step / scale;
  if (range.min !== undefined) next = Math.max(next, range.minExclusive && next <= range.min ? Math.min(value, range.min + margin) : range.min);
  if (range.max !== undefined) next = Math.min(next, range.maxExclusive && next >= range.max ? Math.max(value, range.max - margin) : range.max);
  return next;
}
