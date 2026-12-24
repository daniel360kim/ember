import type { Range } from "../../../ui/number";

/** How a setting is dragged: by ratio, because twice as much is the same step everywhere. */

export interface Track {
  low: number;
  high: number;
  /** The left end of the slider means that it is switched off. */
  zero: boolean;
  integer: boolean;
}

/** How many times more or less than usual can be reached with the slider. */
const REACH = 8;
/** Place of `low` on a slider that also has a zero. */
const FIRST = 0.02;

/** The range of the slider: around the usual value, wide enough for the present one, and within what is allowed. */
export function trackOf(usual: number, value: number, range: Range): Track | null {
  const middle = usual > 0 ? usual : value;
  if (!(middle > 0) || !(value >= 0)) return null;
  const least = range.integer ? Math.max(1, range.min ?? 1) : (range.min ?? 0);
  const low = Math.max(middle / REACH, least, 1e-9);
  const high = Math.min(middle * REACH, range.max ?? Infinity);
  return { low: value > 0 ? Math.min(low, value) : low, high: Math.max(high, value), zero: range.min === 0 && !range.minExclusive, integer: range.integer ?? false };
}

/** Where a value stands on the slider, 0 to 1. */
export function placeOf(value: number, { low, high, zero }: Track): number {
  if (value <= 0) return 0;
  const share = high > low ? Math.log(value / low) / Math.log(high / low) : 1;
  return zero ? FIRST + (1 - FIRST) * share : share;
}

/** The value at a place, to three digits. */
export function valueAt(place: number, { low, high, zero, integer }: Track): number {
  if (zero && place < FIRST / 2) return 0;
  const share = zero ? Math.max(0, (place - FIRST) / (1 - FIRST)) : place;
  const value = Math.min(high, Math.max(low, low * (high / low) ** share));
  return integer ? Math.round(value) : Number(value.toPrecision(3));
}
