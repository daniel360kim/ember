import uPlot from "uplot";
import { locate } from "../lib/sample";
import { displayUnit, unitLabel, type UnitMeta } from "../lib/units";

type Values = ArrayLike<number | null | undefined>;

export interface LineSeries {
  /** Stable name; hiding other series never changes this one's colour. */
  id: string;
  label: string;
  /** Stored values, SI. Null, undefined and NaN leave a gap. */
  y: Values;
  /** Own x values, when they differ from those of the chart. */
  x?: ArrayLike<number>;
  /** Series with different display units are drawn in separate panes that share the x axis. */
  unit?: UnitMeta;
  /** Defaults to the series palette in order. */
  color?: string;
  /** For references: a command next to a response, a model next to a measurement. */
  dashed?: boolean;
  /** "points": single samples, with nothing drawn or read off between them. */
  kind?: "line" | "bars" | "points";
  /** Id of the series this one accompanies, like the raw data behind a smoothed curve. It is hidden with it and not in the legend. */
  behind?: string;
  /** Shaded range around the line, e.g. the 5th to 95th percentile. The label follows that of the line; it is empty where that says it all. */
  band?: { low: Values; high: Values; label: string };
  /** Only colour and value in the legend, for a series that the page names elsewhere. Its name is still in the tooltip, the table and exports. */
  unnamed?: boolean;
  /** Stacks the series on these values and fills the space between. The legend, the table and the CSV file give `y` alone. */
  above?: Values;
}

export interface Pane {
  /** Label of the common display unit. */
  unit: string;
  series: LineSeries[];
}

/** Label of the unit a quantity is shown in, which decides the pane it goes to. */
export const shownUnit = (unit: UnitMeta | undefined): string => unitLabel(displayUnit(unit ?? {}).unit);

/** Splits series by display unit, in order of first appearance. */
export function panesOf(series: readonly LineSeries[]): Pane[] {
  const panes = new Map<string, Pane>();
  for (const s of series) {
    const unit = shownUnit(s.unit);
    const pane = panes.get(unit);
    if (pane) pane.series.push(s);
    else panes.set(unit, { unit, series: [s] });
  }
  return [...panes.values()];
}

/**
 * Values as they are drawn: display units, with null where there is nothing to draw. A
 * logarithmic axis cannot show zero and below.
 */
export function toDrawn(values: Values, unit: UnitMeta | undefined, log = false): (number | null | undefined)[] | Float64Array | Float32Array {
  const { scale } = displayUnit(unit ?? {});
  const drawable = (v: number | null | undefined): v is number => typeof v === "number" && Number.isFinite(v) && (!log || v > 0);
  let whole = true;
  for (let i = 0; whole && i < values.length; i++) whole = drawable(values[i]);
  if (whole && scale === 1 && (values instanceof Float32Array || values instanceof Float64Array)) return values;
  if (whole) return Float64Array.from({ length: values.length }, (_, i) => (values[i] as number) * scale);
  return Array.from({ length: values.length }, (_, i) => {
    const v = values[i];
    return drawable(v) ? v * scale : v === undefined ? undefined : null;
  });
}

/** Column layout of a pane: x, then for each series its line and, if it has one, its band or the area of the stack. */
export function columnsOf(series: LineSeries): number {
  return series.band || series.above ? 3 : 1;
}

function drawnColumns({ y, above, band, unit }: LineSeries, log: boolean) {
  const top = above ? Array.from(y, (v, i) => (typeof v === "number" ? v + (above[i] ?? NaN) : v)) : y;
  const edges = above ? [above, top] : band ? [band.low, band.high] : [];
  return [top, ...edges].map((v) => toDrawn(v, unit, log));
}

/** The data of one pane. Series with their own x are merged onto a common axis. */
export function alignPane(x: ArrayLike<number>, series: readonly LineSeries[], log = false): uPlot.AlignedData {
  const plain = (v: ArrayLike<number>) => (Array.isArray(v) || ArrayBuffer.isView(v) ? v : Array.from(v)) as number[];
  if (series.every((s) => !s.x || s.x === x)) return [plain(x), ...series.flatMap((s) => drawnColumns(s, log))] as uPlot.AlignedData;
  // join() marks what it had to invent as undefined, which lines run across; null stays a gap.
  return uPlot.join(series.map((s) => [plain(s.x ?? x), ...drawnColumns(s, log)] as uPlot.AlignedData));
}

/**
 * The step in which the values of these series are worth printing, in drawn units: a few thousandths of the
 * largest one. Anything finer cannot be told apart in the picture and would only make digits flicker.
 */
export function readableStep(series: readonly LineSeries[]): number {
  let largest = 0;
  for (const { y, unit } of series) {
    const { scale } = displayUnit(unit ?? {});
    for (let i = 0; i < y.length; i++) if (Number.isFinite(y[i])) largest = Math.max(largest, Math.abs(y[i]! * scale));
  }
  return largest > 0 ? 10 ** (Math.floor(Math.log10(largest)) - 3) : 0;
}

/** Value of a series, in stored units, at the sample nearest to an x value. */
export function valueAt(series: LineSeries, x: ArrayLike<number>, at: number): number | null {
  const own = series.x ?? x;
  if (own.length === 0) return null;
  const { index, fraction } = locate(own, at);
  const step = own.length > 1 ? (own[own.length - 1]! - own[0]!) / (own.length - 1) : Infinity;
  // Outside the recorded span there is no value, rather than the last one.
  if (at < own[0]! - step || at > own[own.length - 1]! + step) return null;
  const nearest = Math.min(fraction > 0.5 ? index + 1 : index, series.y.length - 1);
  if (series.kind === "points" && Math.abs(own[nearest]! - at) > 1e-6 * Math.max(1, Math.abs(at))) return null;
  const v = series.y[nearest];
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

/** Labels of axis ticks: as many decimals as the spacing needs, and k or M for large numbers. */
export function tickLabels(ticks: readonly (number | null)[], spacing: number): string[] {
  const largest = Math.max(0, ...ticks.map((t) => Math.abs(t ?? 0)));
  const [divisor, suffix] = largest >= 1e7 ? [1e6, "M"] : largest >= 1e5 ? [1e3, "k"] : [1, ""];
  const step = spacing / divisor;
  const tiny = largest > 0 && largest < 1e-3;
  // Enough to write the step itself: 0.25 needs two.
  let decimals = 0;
  while (decimals < 10 && Math.abs(step * 10 ** decimals - Math.round(step * 10 ** decimals)) > 1e-6 * step * 10 ** decimals) decimals++;
  return ticks.map((t) => {
    if (t === null) return "";
    if (t === 0) return "0";
    if (tiny) return t.toExponential(1).replace(".0e", "e");
    return `${(t / divisor).toLocaleString("en-US", { minimumFractionDigits: decimals, maximumFractionDigits: decimals, useGrouping: Math.abs(t / divisor) >= 1e4 })}${suffix}`;
  });
}

/** Labels of a logarithmic axis, each by its own size. uPlot passes null for ticks without a label. */
export function logTickLabels(ticks: readonly (number | null)[]): string[] {
  return ticks.map((t) => (t === null ? "" : t >= 1e-3 && t < 1e5 ? String(Number(t.toPrecision(3))) : t.toExponential(0).replace("e+", "e")));
}

export interface Bins {
  /** One more than there are bins. */
  edges: number[];
  counts: number[];
}

/** Equal bins with round edges. Their width follows the spread of the data (Freedman-Diaconis), unless that is too coarse for values in separate groups (Sturges). */
export function histogram(values: ArrayLike<number>): Bins {
  const sorted = Float64Array.from(Array.from(values).filter(Number.isFinite)).sort();
  const n = sorted.length;
  if (n === 0) return { edges: [], counts: [] };
  const [min, max] = [sorted[0]!, sorted[n - 1]!];
  // Values that differ by less than a thousandth are one value, and no distribution.
  if (max - min <= 1e-3 * Math.max(Math.abs(min), Math.abs(max))) {
    const half = Math.abs(max) / 10 || 0.5;
    return { edges: [min - half, max + half], counts: [n] };
  }
  const quartile = (q: number) => sorted[Math.round(q * (n - 1))]!;
  const width = Math.min((2 * (quartile(0.75) - quartile(0.25))) / Math.cbrt(n) || (max - min) / 10, (max - min) / (1 + Math.log2(n)));
  const rough = Math.max(width, (max - min) / 60);
  const power = 10 ** Math.floor(Math.log10(rough));
  const away = (s: number) => Math.abs(Math.log(s / rough));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).reduce((best, s) => (away(s) < away(best) ? s : best));
  const first = Math.floor(min / step);
  const count = Math.max(1, Math.floor(max / step) - first + 1);
  const counts = new Array<number>(count).fill(0);
  for (const v of sorted) counts[Math.min(count - 1, Math.floor(v / step) - first)]!++;
  return { edges: Array.from({ length: count + 1 }, (_, i) => Number(((first + i) * step).toPrecision(12))), counts };
}
