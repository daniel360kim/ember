import type { UnitMeta } from "@studio/lib/units";

/** Shown where there is no value. */
export const NO_VALUE = "–";

interface Quantity {
  unit: string;
  decimals: number;
  /** Characters that the usual values need, sign included: the room that is kept for them. */
  width: number;
}

/** Units and digits of everything the ground station shows, in one place. A digit that only shows noise is left out. */
export const QUANTITIES = {
  altitude: { unit: "m", decimals: 1, width: 5 },
  /** Vertical speed. */
  climb: { unit: "m/s", decimals: 1, width: 5 },
  /** Tilt, lean, spin. */
  angle: { unit: "°", decimals: 1, width: 5 },
  /** Nozzle angles. */
  nozzle: { unit: "°", decimals: 2, width: 5 },
  /** Servo angles. */
  servo: { unit: "°", decimals: 1, width: 5 },
  rate: { unit: "°/s", decimals: 1, width: 7 },
  accel: { unit: "g", decimals: 2, width: 6 },
  volts: { unit: "V", decimals: 2, width: 5 },
  pressure: { unit: "Pa", decimals: 0, width: 6 },
  temperature: { unit: "°C", decimals: 1, width: 5 },
  /** Of the main loop. */
  loop: { unit: "µs", decimals: 0, width: 6 },
  /** Round trip of a ping. */
  trip: { unit: "ms", decimals: 0, width: 4 },
  frames: { unit: "/s", decimals: 0, width: 3 },
  seconds: { unit: "s", decimals: 1, width: 6 },
  count: { unit: "", decimals: 0, width: 4 },
} as const satisfies Record<string, Quantity>;

export type QuantityName = keyof typeof QUANTITIES;

/** The digits alone, always as many behind the point: "12.0". */
export function digits(value: number | null | undefined, of: QuantityName): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return NO_VALUE;
  const text = value.toFixed(QUANTITIES[of].decimals);
  return Number(text) === 0 ? text.replace("-", "") : text;
}

/** With the unit: "12.0 m", "3.4°". */
export function show(value: number | null | undefined, of: QuantityName): string {
  const text = digits(value, of);
  const { unit } = QUANTITIES[of];
  return text === NO_VALUE || !unit ? text : unit === "°" ? `${text}°` : `${text} ${unit}`;
}

/** The unit for a chart or a number field. The tables are in the units shown here. */
export const unitOf = (of: QuantityName): UnitMeta => ({ unit: ({ "°": "deg", "°/s": "deg/s" } as Record<string, string>)[QUANTITIES[of].unit] ?? QUANTITIES[of].unit });

const two = (n: number): string => String(n).padStart(2, "0");

/** A clock for how long something has lasted: "0:42", "12:05", "1:02:03". Seconds that are not over do not count. */
export function clockTime(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return NO_VALUE;
  const s = Math.max(0, Math.floor(seconds + 1e-6));
  const minutes = Math.floor(s / 60);
  return minutes < 60 ? `${minutes}:${two(s % 60)}` : `${Math.floor(minutes / 60)}:${two(minutes % 60)}:${two(s % 60)}`;
}

/** How long a phase lasted: tenths matter while it is short. */
export const lasted = (seconds: number): string => (seconds < 60 ? `${Math.max(0, seconds).toFixed(1)} s` : clockTime(seconds));

/** Time from the launch: "T+3.2 s". */
export const sinceLaunch = (seconds: number): string => `T${seconds < 0 ? "−" : "+"}${Math.abs(seconds).toFixed(1)} s`;

export function fileSize(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes)) return NO_VALUE;
  if (bytes < 1000) return `${bytes} B`;
  return bytes < 1e6 ? `${(bytes / 1e3).toFixed(1)} kB` : `${(bytes / 1e6).toFixed(1)} MB`;
}
