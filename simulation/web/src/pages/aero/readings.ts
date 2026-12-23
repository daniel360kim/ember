import type { AeroResult, AeroSample, AeroSeries, Analysis } from "../../api/types";
import type { LineSeries } from "../../charts";
import { SERIES, theme } from "../../lib/theme";
import type { UnitMeta } from "../../lib/units";
import { ALPHA_ENDS, DEG, distinct, endFor, MACH_ENDS, pointSeries, samplesAtAngle, samplesAtMach, type Source } from "./curves";

/** The six charts: which curves and samples each of them draws. */

const STATION: UnitMeta = { unit: "m", display_unit: "mm", display_scale: 1000 };
const SLOPE: UnitMeta = { unit: "1/rad" };
const PLAIN: UnitMeta = {};

/** The flight model has the first colour everywhere; sources take the others. */
const MODEL = SERIES[0];
export const SOURCE_COLORS = SERIES.slice(1);
/** Shades of the model's colour for the parts of its drag, from the bottom of the stack up. */
const PARTS = [
  { id: "ca_friction", label: "Friction", color: "#1C6A8C" },
  { id: "ca_pressure", label: "Pressure", color: "#58A9C7" },
  { id: "ca_base", label: "Base", color: "#A9CBD8" },
] as const;

/** Where the coefficients are read, and how far the axes go. */
export interface ReadingPoint {
  mach: number;
  alphaDeg: number;
  machEnd: number;
  alphaEnd: number;
}

type Chosen = { [K in keyof ReadingPoint]: number | null };

/** Largest angle, deg, that says something about stability in normal flight. */
const SMALL = 10;

/** What nobody has chosen follows the vehicle and the samples, so that these can be compared at once. */
export function readingPoint(chosen: Chosen, topMach: number, samples: readonly AeroSample[]): ReadingPoint {
  const machs = distinct(samples.map((s) => s.mach), 3);
  const alphas = distinct(samples.map((s) => s.alpha * DEG), 2);
  const mach = chosen.mach ?? machs.toSorted((a, b) => Math.abs(a - topMach) - Math.abs(b - topMach))[0] ?? topMach;
  const tilted = distinct(samples.filter((s) => s.cp !== null).map((s) => s.alpha * DEG), 2);
  const alphaDeg = chosen.alphaDeg ?? tilted.find((a) => a <= SMALL) ?? 0;
  const reaches = (end: number | null, value: number) => (end !== null && end >= value ? end : null);
  return {
    mach,
    alphaDeg,
    machEnd: reaches(chosen.machEnd, mach) ?? endFor(MACH_ENDS, Math.max(topMach, mach, ...machs)),
    alphaEnd: reaches(chosen.alphaEnd, alphaDeg) ?? (alphas.length > 0 ? endFor(ALPHA_ENDS, Math.max(alphaDeg, ...alphas)) : 180),
  };
}

/** Curves of one sweep: what flies, and the built-in model alone when a database corrects it. */
export interface Curves {
  model: AeroResult;
  builtIn: AeroResult | null;
}

const byMach = (result: AeroResult, name: AeroSeries) => result.series[name].map((row) => row[0] ?? null);
const byAngle = (result: AeroResult, name: AeroSeries) => result.series[name][0] ?? [];

type Column = (result: AeroResult, name: AeroSeries) => (number | null)[];

function lines({ model, builtIn }: Curves, x: (r: AeroResult) => number[], column: Column, name: AeroSeries, unit: UnitMeta): LineSeries[] {
  const flown: LineSeries = { id: "model", label: builtIn ? "Flight model" : "Built-in", color: MODEL, unit, x: x(model), y: column(model, name) };
  return builtIn ? [{ id: "built-in", label: "Built-in alone", dashed: true, color: theme.textDim, unit, x: x(builtIn), y: column(builtIn, name) }, flown] : [flown];
}

/** The range the centre of gravity moves through while the motors burn. */
function gravity(cg: Analysis["cg"], x: number[]): LineSeries {
  const all = (value: number) => x.map(() => value);
  return { id: "cg", label: "CG", color: theme.text, unit: STATION, x, y: all(cg.loaded), band: { low: all(Math.min(cg.loaded, cg.empty)), high: all(Math.max(cg.loaded, cg.empty)), label: "during burn" } };
}

export interface MachCharts {
  force: LineSeries[];
  slope: LineSeries[];
  centre: LineSeries[];
}

/** Against Mach number at one angle of attack. `burning`: the model while the exhaust fills the base. */
export function machCharts(curves: Curves, burning: AeroResult | null, cg: Analysis["cg"], alphaDeg: number, sources: readonly Source[]): MachCharts {
  const x = (r: AeroResult) => r.mach;
  const parts = curves.builtIn ?? curves.model;
  const points = (quantity: "ca" | "cn_alpha" | "cp", unit: UnitMeta) => pointSeries(sources, (samples) => samplesAtAngle(samples, alphaDeg, quantity), (s) => s.mach, quantity, unit);

  let below: number[] = parts.mach.map(() => 0);
  const stack = PARTS.map(({ id, label, color }): LineSeries => {
    const y = byMach(parts, id).map((v) => v && Number(v.toFixed(4)));
    const series: LineSeries = { id, label, color, x: parts.mach, y, above: below };
    below = below.map((v, i) => v + (y[i] ?? NaN));
    return series;
  });
  const [builtIn, model] = curves.builtIn ? lines(curves, x, byMach, "ca", PLAIN) : [undefined, ...lines(curves, x, byMach, "ca", PLAIN)];
  return {
    force: [
      ...stack,
      ...(builtIn ? [builtIn] : []),
      { ...model!, label: "Coasting" },
      ...(burning ? [{ id: "burning", label: "Burning", dashed: true, color: theme.ember, x: burning.mach, y: byMach(burning, "ca") }] : []),
      ...points("ca", PLAIN),
    ],
    slope: [...lines(curves, x, byMach, "cn_alpha", SLOPE), ...points("cn_alpha", SLOPE)],
    centre: [gravity(cg, curves.model.mach), ...lines(curves, x, byMach, "cp", STATION), ...points("cp", STATION)],
  };
}

export interface AngleCharts {
  force: LineSeries[];
  normal: LineSeries[];
  centre: LineSeries[];
}

/** Against the angle of attack, in degrees, at one Mach number. */
export function angleCharts(curves: Curves, cg: Analysis["cg"], mach: number, sources: readonly Source[]): AngleCharts {
  const x = (r: AeroResult) => r.alpha_deg;
  const points = (quantity: "ca" | "cn" | "cp", unit: UnitMeta) => pointSeries(sources, (samples) => samplesAtMach(samples, mach, quantity), (s) => s.alpha * DEG, quantity, unit);
  return {
    force: [...lines(curves, x, byAngle, "ca", PLAIN), ...points("ca", PLAIN)],
    normal: [...lines(curves, x, byAngle, "cn", PLAIN), ...points("cn", PLAIN)],
    // Flying tail first there is no normal force again, and nowhere it could act.
    centre: [gravity(cg, curves.model.alpha_deg), ...lines(curves, x, (r, name) => byAngle(r, name).map((v, i) => (r.alpha_deg[i]! > 179 ? null : v)), "cp", STATION), ...points("cp", STATION)],
  };
}
