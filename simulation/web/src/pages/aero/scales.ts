import { type ColorScale } from "../../lib/color";
import type { FlowQuantity } from "./flow";
import { quantile } from "./surface";

/** Colour scales whose ends are round numbers and which a few extreme points do not decide. */

const ROUND = [1, 1.2, 1.6, 2, 2.4, 3, 4, 5, 6, 8, 10];

/** The next round number, whose quarters are short numbers as well. */
export function roundUp(value: number): number {
  if (!(value > 0)) return 0;
  const power = 10 ** Math.floor(Math.log10(value));
  return Number((ROUND.find((r) => r * power >= value * 0.999)! * power).toPrecision(6));
}

/** Share of the points that have to fit into the scale. The rest takes the colour of its ends. */
const MOST = 0.985;

/** Around `centre`, the undisturbed value, which is grey. */
export function centredScale(values: ArrayLike<number>, centre: number, least: number, weights?: ArrayLike<number>): ColorScale {
  const reach = quantile(Array.from(values, (v) => Math.abs(v - centre)), MOST, weights);
  const half = Math.max(least, roundUp(Number.isNaN(reach) ? 0 : reach));
  return { map: "diverging", min: centre - half, max: centre + half };
}

/** From a low to a high value in four round steps, which are the labels of a ColorBar. */
export function plainScale(values: ArrayLike<number>): ColorScale {
  const [low, high] = [quantile(values, 1 - MOST), quantile(values, MOST)];
  if (Number.isNaN(low)) return { map: "sequential", min: 0, max: 1 };
  let step = roundUp(Math.max((high - low) / 4, 1e-3 * Math.abs(high), 1e-6));
  let min = 0;
  for (; ; step = roundUp(1.05 * step)) {
    min = Math.floor(low / step + 1e-6) * step;
    if (min + 4.001 * step >= high) break;
  }
  return { map: "sequential", min: Number(min.toPrecision(6)), max: Number((min + 4 * step).toPrecision(6)) };
}

/** The scale of a slice. Pressure on the skin has its own, by area, which slices share. */
export function scaleFor(quantity: FlowQuantity, values: ArrayLike<number>): ColorScale {
  switch (quantity) {
    case "cp":
      return centredScale(values, 0, 0.02);
    case "vorticity":
      return centredScale(values, 0, 1e-3);
    case "mach":
    case "speed":
      return plainScale(values); // other colours than those of the pressure, which may be next to them on the skin
  }
}
