/**
 * Units. Everything stored and sent is SI; a field may name a unit people prefer to read
 * (`display_unit`, `display_scale`), and may be typed in any unit of the same kind.
 */

/** The unit annotations our JSON Schemas and channel definitions carry. */
export interface UnitMeta {
  unit?: string;
  display_unit?: string;
  display_scale?: number;
}

/** What to show: multiply the stored value by `scale` and write `unit` after it. */
export interface DisplayUnit {
  unit: string;
  scale: number;
}

export function displayUnit(meta: UnitMeta): DisplayUnit {
  return meta.display_unit
    ? { unit: meta.display_unit, scale: meta.display_scale ?? 1 }
    : { unit: meta.unit ?? "", scale: 1 };
}

const LABELS: Record<string, string> = { "-": "", x: "×", deg: "°", "deg/s": "°/s", "deg/s^2": "°/s²", "deg s": "° s" };
const SUPERSCRIPT: Record<string, string> = { "2": "²", "3": "³", "4": "⁴" };

/** "kg m^2" becomes "kg m²", "rad/s/rtHz" becomes "rad/s/√Hz". */
export function unitLabel(unit: string): string {
  return LABELS[unit] ?? unit.replace(/\^([234])/g, (_, d: string) => SUPERSCRIPT[d]!).replace("rtHz", "√Hz");
}

type Conversion = readonly [scale: number, offset?: number];

/** Accepted spellings per stored unit: SI value = typed * scale + offset. */
const TYPED: Record<string, Record<string, Conversion>> = {
  m: { mm: [1e-3], cm: [1e-2], m: [1], km: [1e3], in: [0.0254], '"': [0.0254], ft: [0.3048], "'": [0.3048], mi: [1609.344] },
  kg: { mg: [1e-6], g: [1e-3], kg: [1], oz: [0.028349523125], lb: [0.45359237] },
  s: { ms: [1e-3], s: [1], min: [60], h: [3600] },
  min: { min: [1], h: [60], s: [1 / 60] },
  N: { n: [1], kn: [1e3], lbf: [4.4482216152605], kgf: [9.80665] },
  "m/s": { "m/s": [1], "km/h": [1 / 3.6], kph: [1 / 3.6], mph: [0.44704], "ft/s": [0.3048], fps: [0.3048], kt: [0.514444] },
  Pa: { pa: [1], hpa: [100], mbar: [100], kpa: [1e3], bar: [1e5], atm: [101325], psi: [6894.757293168], inhg: [3386.389] },
  K: { k: [1], c: [1, 273.15], "°c": [1, 273.15], f: [5 / 9, 273.15 - 160 / 9], "°f": [5 / 9, 273.15 - 160 / 9] },
  deg: { deg: [1], "°": [1], rad: [180 / Math.PI] },
  "deg/s": { "deg/s": [1], "°/s": [1], dps: [1], "rad/s": [180 / Math.PI], rpm: [6] },
  rad: { rad: [1], deg: [Math.PI / 180], "°": [Math.PI / 180] },
  "rad/s": { "rad/s": [1], "deg/s": [Math.PI / 180], "°/s": [Math.PI / 180], dps: [Math.PI / 180], hz: [2 * Math.PI] },
  "m^2": { "mm^2": [1e-6], mm2: [1e-6], "cm^2": [1e-4], cm2: [1e-4], "m^2": [1], m2: [1], "in^2": [6.4516e-4], in2: [6.4516e-4] },
  "kg/m^3": { "kg/m^3": [1], "kg/m3": [1], "g/cm^3": [1e3], "g/cm3": [1e3], "g/cc": [1e3] },
};

const QUANTITY = /^([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)\s*(.*)$/i;

/**
 * Reads what a person typed into a number field and returns the stored (SI) value, or null
 * when it is not a number or the unit does not fit. A bare number is in the display unit.
 */
export function parseQuantity(text: string, meta: UnitMeta = {}): number | null {
  const match = QUANTITY.exec(text.trim().replace(/^−/, "-").replace(/(\d),(?=\d{3}\b)/g, "$1"));
  if (!match) return null;
  const number = Number(match[1]);
  const suffix = match[2]!.trim();
  const display = displayUnit(meta);
  if (!suffix || suffix === display.unit || suffix === unitLabel(display.unit)) return clean(number / display.scale);
  const conversion = TYPED[meta.unit ?? ""]?.[suffix.toLowerCase()];
  return conversion ? clean(number * conversion[0] + (conversion[1] ?? 0)) : null;
}

/** Drops the binary noise of a unit conversion: 0.30000000000000004 becomes 0.3. */
export function clean(value: number): number {
  return Number(value.toPrecision(12));
}
