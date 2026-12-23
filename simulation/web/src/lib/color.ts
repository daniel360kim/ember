/** Colour maps for scalar fields, the same in charts, 3D scenes and their legends. */

export type Rgb = [r: number, g: number, b: number];

const toLinear = (c: number) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const toGamma = (c: number) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);

export function parseHex(hex: string): Rgb {
  return [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255) as Rgb;
}

/** OKLab, in which equal distances look equally different. */
export function toOklab(rgb: Rgb): Rgb {
  const [r, g, b] = rgb.map(toLinear) as Rgb;
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s, 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
}

function fromOklab([L, a, b]: Rgb): Rgb {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  const linear = [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s, -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s];
  return linear.map((c) => Math.min(1, Math.max(0, toGamma(Math.max(0, c))))) as Rgb;
}

const mix = (a: Rgb, b: Rgb, t: number): Rgb => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const distance = (a: Rgb, b: Rgb): number => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

/**
 * Colours the maps pass through. All start light enough to be seen on the dark background.
 * `sequential` is for any magnitude, `thermal` for heat, thrust and loads, `diverging` for
 * values either side of zero, which is grey.
 */
const STOPS = {
  sequential: ["#4C3FA0", "#2E74BF", "#12A5A8", "#5FCB6A", "#EBE24C"],
  thermal: ["#5E2140", "#A32B3B", "#E4572E", "#FFA23A", "#FFF0B0"],
  diverging: ["#5CD6FF", "#1E93CB", "#646C7E", "#D9722B", "#FFB57A"],
} as const;

export type ColormapName = keyof typeof STOPS;

export const COLORMAPS = Object.keys(STOPS) as ColormapName[];

const SIZE = 256;

/** A colour map as 256 steps that are equally far apart to the eye. */
class Colormap {
  private readonly table: Rgb[];

  constructor(stops: readonly string[]) {
    const lab = stops.map((hex) => toOklab(parseHex(hex)));
    const along = [0];
    for (let i = 1; i < lab.length; i++) along.push(along[i - 1]! + distance(lab[i - 1]!, lab[i]!));
    this.table = Array.from({ length: SIZE }, (_, k) => {
      const s = (k / (SIZE - 1)) * along.at(-1)!;
      const i = Math.min(Math.max(1, along.findIndex((a) => a >= s)), lab.length - 1);
      return fromOklab(mix(lab[i - 1]!, lab[i]!, (s - along[i - 1]!) / (along[i]! - along[i - 1]!)));
    });
  }

  /** Colour at 0 to 1, gamma-encoded components from 0 to 1. Values outside are clamped. */
  at(t: number): Rgb {
    return this.table[Math.round(Math.min(Math.max(t, 0), 1) * (SIZE - 1))]!;
  }

  css(t: number): string {
    return `rgb(${this.at(t).map((c) => Math.round(c * 255)).join(" ")})`;
  }

  /** The whole map as a CSS gradient. */
  gradient(direction = "to right"): string {
    const stops = Array.from({ length: 17 }, (_, i) => this.css(i / 16));
    return `linear-gradient(${direction}, ${stops.join(", ")})`;
  }

  /** RGBA bytes, for a texture. */
  bytes(): Uint8Array<ArrayBuffer> {
    return Uint8Array.from(this.table.flatMap((rgb) => [...rgb.map((c) => Math.round(c * 255)), 255]));
  }
}

const maps = new Map<ColormapName, Colormap>();

export function colormap(name: ColormapName): Colormap {
  let map = maps.get(name);
  if (!map) maps.set(name, (map = new Colormap(STOPS[name])));
  return map;
}

/** Which values the two ends of a colour map stand for. */
export interface ColorScale {
  map: ColormapName;
  min: number;
  max: number;
}

/** Scale that covers the finite values; a diverging one is symmetric about zero. */
export function fitScale(values: ArrayLike<number>, map: ColormapName = "sequential"): ColorScale {
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < values.length; i++) {
    const v = values[i]!;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (min > max) return { map, min: 0, max: 1 };
  if (map === "diverging") {
    const reach = Math.max(Math.abs(min), Math.abs(max)) || 1;
    return { map, min: -reach, max: reach };
  }
  return { map, min, max: max > min ? max : min + 1 };
}

export const scaleColor = ({ map, min, max }: ColorScale, value: number): Rgb => colormap(map).at((value - min) / (max - min));
