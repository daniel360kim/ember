import type { HowToRead, LogReading } from "../../../api/types";
import type { SelectOption } from "../../../ui";

/** Which column of a table is what, and in which unit. */

/** Every quantity counts on one clock, unless the table has a second one for it. */
const CLOCK = "time.";

/** Units people meet in the exports of altimeters, by the SI unit of the quantity; a part of UNITS in ember_sim/sysid/tables.py. */
const UNITS: Record<string, [label: string, scale: number][]> = {
  s: [["s", 1], ["ms", 1e-3], ["µs", 1e-6], ["min", 60]],
  m: [["m", 1], ["ft", 0.3048], ["cm", 1e-2], ["km", 1e3]],
  "m/s": [["m/s", 1], ["ft/s", 0.3048], ["km/h", 1 / 3.6], ["mph", 0.44704]],
  "m/s^2": [["g", 9.80665], ["m/s²", 1], ["mg", 9.80665e-3], ["ft/s²", 0.3048]],
  Pa: [["hPa", 100], ["Pa", 1], ["kPa", 1e3], ["bar", 1e5], ["psi", 6894.757], ["inHg", 3386.389]],
  rad: [["°", Math.PI / 180], ["rad", 1]],
  "rad/s": [["°/s", Math.PI / 180], ["rad/s", 1]],
  deg: [["°", 1]],
};

/** Other ways to write them. */
const SPELLINGS: Record<string, string> = {
  sec: "s", seconds: "s", msec: "ms", us: "µs", feet: "ft", meters: "m", metres: "m", mps: "m/s", fps: "ft/s", kph: "km/h", gs: "g", "m/s2": "m/s²", "m/s^2": "m/s²", "m/s/s": "m/s²", mbar: "hpa", mb: "hpa",
  deg: "°", degrees: "°", "deg/s": "°/s", dps: "°/s",
};

/** The factor that the title of a column asks for: "Altitude (ft)", "accel_g". SI if it does not say. */
function scaleInTitle(title: string, unit: string): number {
  const word = (/[([]([^)\]]+)[)\]]\s*$/.exec(title)?.[1] ?? title.split(/[\s_]+/).at(-1)!).trim().toLowerCase();
  const wanted = SPELLINGS[word] ?? word;
  return (UNITS[unit] ?? []).find(([label]) => label.toLowerCase() === wanted)?.[1] ?? 1;
}

export interface ColumnRow {
  title: string;
  /** Values of the first rows, as they are in the file. */
  first: string[];
  /** What it is taken for; null for a column nobody uses. */
  quantity: string | null;
  /** SI unit of that. */
  unit: string;
  /** Factor to SI, negative for an axis that points the other way. */
  scale: number;
}

/** How a log is read right now: as corrected, else as guessed. */
export function readingNow(log: Pick<LogReading, "guesses" | "scales">, how: HowToRead): Pick<HowToRead, "columns" | "scales"> {
  return Object.keys(how.columns).length > 0 ? how : { columns: log.guesses, scales: log.scales };
}

/** The quantity whose unit counts: that of a clock of its own is a time. */
const unitOf = (quantity: string, quantities: LogReading["quantities"]): string => quantities[quantity.startsWith(CLOCK) ? "time" : quantity]?.unit ?? "";

/** One row for each column of the file. */
export function columnRows(log: Pick<LogReading, "columns" | "preview" | "guesses" | "scales" | "quantities">, how: HowToRead): ColumnRow[] {
  const { columns, scales } = readingNow(log, how);
  const used = new Map(Object.entries(columns).map(([quantity, title]) => [title, quantity]));
  return log.columns.map((title, i) => {
    const quantity = used.get(title) ?? null;
    return { title, first: log.preview.map((row) => row[i] ?? "").slice(0, 3), quantity, unit: quantity ? unitOf(quantity, log.quantities) : "", scale: (quantity && scales[quantity]) || 1 };
  });
}

/** Takes a column for something else; null for nothing. A quantity has one column, so another one loses it. */
export function assign(log: Pick<LogReading, "guesses" | "scales" | "quantities">, how: HowToRead, title: string, quantity: string | null): HowToRead {
  const now = readingNow(log, how);
  const columns = Object.fromEntries(Object.entries(now.columns).filter(([q, t]) => t !== title && q !== quantity));
  const scales = Object.fromEntries(Object.entries(now.scales).filter(([q]) => q in columns));
  if (quantity) {
    columns[quantity] = title;
    scales[quantity] = scaleInTitle(title, unitOf(quantity, log.quantities));
  }
  return { ...how, columns, scales };
}

export function rescale(log: Pick<LogReading, "guesses" | "scales">, how: HowToRead, quantity: string, scale: number): HowToRead {
  const now = readingNow(log, how);
  return { ...how, columns: now.columns, scales: { ...now.scales, [quantity]: scale } };
}

/** Units to choose from for a quantity, with the present factor among them even if nobody knows it. */
export function unitOptions({ unit, scale }: Pick<ColumnRow, "unit" | "scale">): SelectOption<number>[] {
  const known = (UNITS[unit] ?? []).map(([label, value]) => ({ value, label }));
  const size = Math.abs(scale);
  return known.some((o) => sameScale(o.value, size)) ? known : [...known, { value: size, label: `× ${Number(size.toPrecision(4))}` }];
}

const sameScale = (a: number, b: number): boolean => Math.abs(a - b) < 1e-3 * a;

/** The factor of the option that stands for a scale. */
export const unitChoice = (row: Pick<ColumnRow, "unit" | "scale">): number => unitOptions(row).find((o) => sameScale(o.value, Math.abs(row.scale)))!.value;

/** Axes that an instrument may have the other way round. */
export const hasDirection = (quantity: string): boolean => /^(specific_force|omega|acceleration|gimbal_command)\b/.test(quantity);

/** Everything a column can be, by instrument. A clock that belongs to one quantity can be kept, but not chosen anew. */
export function quantityOptions(quantities: LogReading["quantities"], present: string | null): SelectOption<string>[] {
  const own = present?.startsWith(CLOCK) ? [{ value: present, label: `Time of ${quantities[present.slice(CLOCK.length)]?.label.toLowerCase() ?? "another column"}`, group: "Clock" }] : [];
  return [{ value: "", label: "Not used" }, ...own, ...Object.entries(quantities).map(([value, { label, group }]) => ({ value, label, group }))];
}
