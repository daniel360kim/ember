import uPlot from "uplot";
import { MONO, SANS, theme, withAlpha } from "../lib/theme";
import type { UnitMeta } from "../lib/units";
import { logTickLabels, tickLabels, type LineSeries } from "./data";

/** Shared look of every uPlot instance. */

/** Width of the y axis. Fixed, so that stacked charts line up. */
export const Y_AXIS = 54;
export const X_AXIS = 22;
const TICK_FONT = `10.5px ${MONO}`;

/** A vertical line at a moment, such as burnout. */
export interface Marker {
  x: number;
  /** Empty where another chart on the page says what the line is. */
  label: string;
}

/** A horizontal line at a limit or a target. */
export interface Limit {
  /** Stored value, SI. */
  y: number;
  label: string;
  /** End of the line at which the label stands: where the curves leave room for it. On the right by default. */
  side?: "left" | "right";
  /** Belongs to the series with this unit; needed when a chart shows several. */
  unit?: UnitMeta;
}

/** A distance between two values at one x, drawn like a dimension line: what a curve is away from a limit. */
export interface Span {
  x: number;
  /** Stored values, SI. */
  from: number;
  to: number;
  label: string;
  color: string;
  /** Belongs to the series with this unit; needed when a chart shows several. */
  unit?: UnitMeta;
}

/** On a logarithmic axis that spans several decades, lines only at the powers of ten. */
const gridFilter: uPlot.Axis.Filter = (_, ticks) => {
  const decades = ticks.filter((t) => t > 0 && Number.isInteger(Math.round(Math.log10(t) * 1e6) / 1e6));
  return decades.length > 2 ? ticks.map((t) => (decades.includes(t) ? t : null)) : ticks;
};

const values = (log: boolean) => (_: uPlot, ticks: (number | null)[], __: number, ___: number, spacing: number) =>
  log ? logTickLabels(ticks) : tickLabels(ticks, spacing);

/** Right padding of the plot area. */
export const RIGHT = 12;

/** Distances between ticks. Without the 2.5 of uPlot, which needs a decimal more than its neighbours. */
const STEPS = Array.from({ length: 25 }, (_, i) => i - 12).flatMap((power) => [1, 2, 5].map((m) => Number(`${m}e${power}`)));
const WHOLE_STEPS = STEPS.filter((step) => step >= 1);

/** For the x axis of lines: no ticks between whole numbers when there are no data between them, as with iterations. */
export const stepsOfData: uPlot.Axis.Incrs = (u) => {
  const x = u.data[0];
  let whole = true;
  for (let i = 0; whole && i < x.length; i++) whole = Number.isInteger(x[i]);
  return whole ? WHOLE_STEPS : STEPS;
};

/** Tick labels that leave room for the name of the axis at its right end. */
function valuesBeside(name: string, log: boolean): uPlot.Axis.Values {
  const format = values(log);
  return (u, ticks, axis, space, spacing) => {
    u.ctx.save();
    u.ctx.font = `11px ${SANS}`;
    const end = u.width - Y_AXIS - RIGHT - u.ctx.measureText(name).width - 6;
    u.ctx.restore();
    return format(u, ticks, axis, space, spacing).map((label, i) => (u.valToPos(ticks[i] ?? 0, "x") + 3.2 * label.length > end ? "" : label));
  };
}

export function xAxis(log: boolean, name: string | null, steps: uPlot.Axis.Incrs = STEPS): uPlot.Axis {
  return {
    show: name !== null,
    stroke: theme.textDim,
    font: TICK_FONT,
    size: X_AXIS,
    gap: 4,
    space: 56,
    ...(!log && { incrs: steps }),
    grid: { stroke: theme.borderSoft, width: 1, ...(log && { filter: gridFilter }) },
    ticks: { show: false },
    values: valuesBeside(name ?? "", log),
  };
}

export function yAxis(log: boolean): uPlot.Axis {
  return {
    scale: "y",
    stroke: theme.textDim,
    font: TICK_FONT,
    size: Y_AXIS,
    gap: 6,
    space: log ? 22 : 30,
    ...(!log && { incrs: STEPS }),
    grid: { stroke: theme.borderSoft, width: 1, ...(log && { filter: gridFilter }) },
    ticks: { show: false },
    values: values(log),
  };
}

const LOG = 3 as uPlot.Scale.Distr;
const LINEAR = 1 as uPlot.Scale.Distr;

/** A scale whose limits come from `range`, which sees the extent of the data. */
export function scale(log: boolean, range: uPlot.Range.Function): uPlot.Scale {
  return { time: false, distr: log ? LOG : LINEAR, range };
}

/** Limits with some air around the data. */
export function padded(min: number | null, max: number | null, log: boolean): uPlot.Range.MinMax {
  if (min === null || max === null) return log ? [1, 10] : [0, 1];
  if (log) return uPlot.rangeLog(min, max, 10, false);
  if (min === 0 && max === 0) return [0, 1];
  // Snaps to zero when the data come close to it.
  return uPlot.rangeNum(min, max, { min: { pad: 0.08, soft: 0, mode: 3 }, max: { pad: 0.08, soft: 0, mode: 3 } });
}

const px = (cssPixels: number): number => cssPixels * devicePixelRatio;

/** Hairlines at events, with names along the top where there is room. Lines `over` the data have to stand out from it. */
export function drawMarkers(u: uPlot, markers: readonly Marker[], labels: boolean, over: boolean): void {
  const { ctx, bbox } = u;
  ctx.save();
  ctx.lineWidth = px(1);
  ctx.strokeStyle = over ? theme.text : theme.textDisabled;
  ctx.fillStyle = theme.textDim;
  ctx.font = `${px(10.5)}px ${SANS}`;
  ctx.textBaseline = "bottom";
  ctx.textAlign = "left";
  let taken = -Infinity;
  for (const { x, label } of [...markers].sort((a, b) => a.x - b.x)) {
    const at = Math.round(u.valToPos(x, "x", true)) + 0.5;
    if (at < bbox.left - 1 || at > bbox.left + bbox.width + 1) continue;
    ctx.beginPath();
    ctx.moveTo(at, bbox.top);
    ctx.lineTo(at, bbox.top + bbox.height);
    ctx.stroke();
    if (!labels) continue;
    const width = ctx.measureText(label).width;
    const right = bbox.left + bbox.width;
    const left = Math.min(Math.max(at - width / 2, bbox.left), right - width);
    if (left < taken) continue;
    ctx.fillText(label, left, bbox.top - px(2));
    taken = left + width + px(8);
  }
  ctx.restore();
}

/** Dashed lines at limits, under the data, named at their right end. */
export function drawLimits(u: uPlot, limits: readonly { at: number; label: string; side?: Limit["side"] }[]): void {
  const { ctx, bbox } = u;
  ctx.save();
  ctx.lineWidth = px(1.25);
  ctx.strokeStyle = theme.textDim;
  ctx.fillStyle = theme.textDim;
  ctx.setLineDash([px(6), px(4)]);
  ctx.font = `${px(10.5)}px ${SANS}`;
  for (const { at, label, side = "right" } of limits) {
    const y = u.valToPos(at, "y", true);
    if (!(y >= bbox.top && y <= bbox.top + bbox.height)) continue;
    ctx.beginPath();
    ctx.moveTo(bbox.left, y);
    ctx.lineTo(bbox.left + bbox.width, y);
    ctx.stroke();
    const above = y - bbox.top > px(16);
    ctx.textBaseline = above ? "bottom" : "top";
    ctx.textAlign = side;
    ctx.fillText(label, side === "left" ? bbox.left + px(4) : bbox.left + bbox.width - px(4), y + (above ? -px(3) : px(3)));
  }
  ctx.restore();
}

/** Dimension lines over the data, with a dot at `to`, where it is measured. The label stands beside a long one, and beyond the start of a short one. */
export function drawSpans(u: uPlot, spans: readonly (Omit<Span, "from" | "to"> & { from: number; to: number })[]): void {
  const { ctx, bbox } = u;
  ctx.save();
  ctx.beginPath();
  ctx.rect(bbox.left, bbox.top, bbox.width, bbox.height);
  ctx.clip();
  ctx.lineWidth = px(1.75);
  ctx.font = `500 ${px(11)}px ${MONO}`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  for (const { x, from, to, label, color } of spans) {
    const at = u.valToPos(x, "x", true);
    const [start, end] = [from, to].map((y) => Math.min(Math.max(u.valToPos(y, "y", true), bbox.top), bbox.top + bbox.height)) as [number, number];
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(at, start);
    ctx.lineTo(at, end);
    ctx.moveTo(at - px(4), start);
    ctx.lineTo(at + px(4), start);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(at, end, px(3), 0, 2 * Math.PI);
    ctx.fill();
    const width = ctx.measureText(label).width;
    const left = at + px(8) + width < bbox.left + bbox.width ? at + px(8) : at - px(8) - width;
    const wanted = Math.abs(end - start) > px(26) ? (start + end) / 2 : start + (start < end ? -px(11) : px(11));
    const middle = Math.min(Math.max(wanted, bbox.top + px(8)), bbox.top + bbox.height - px(8));
    ctx.fillStyle = withAlpha(theme.bg, 0.8); // keeps curves from running through the text
    ctx.fillRect(left - px(3), middle - px(8), width + px(6), px(16));
    ctx.fillStyle = color;
    ctx.fillText(label, left, middle);
  }
  ctx.restore();
}

/** Series options of a line, of bars, or of separate points, which get a ring that keeps them apart from lines and from each other. */
export function lineOptions(color: string, dashed: boolean, kind: LineSeries["kind"]): uPlot.Series {
  if (kind === "bars") {
    return {
      fill: withAlpha(color, 0.85),
      paths: uPlot.paths.bars!({ size: [1, Infinity], gap: 2 }),
      points: { show: false },
    };
  }
  if (kind === "points") return { stroke: color, paths: () => null, points: { show: true, size: 9, width: 1.5, stroke: theme.bg, fill: color } };
  return {
    stroke: color,
    width: dashed ? 1.25 : 1.75,
    ...(dashed && { dash: [5, 3] }),
    // Dots appear by themselves where samples are far apart.
    points: { size: 5, fill: color, width: 0, space: 24 },
  };
}

/** Invisible edge of a band; the fill is drawn between two of them. */
export const bandEdge: uPlot.Series = { width: 0, points: { show: false } };

export const bandFill = (color: string): string => withAlpha(color, 0.16);

/** Parts of a stack lie next to each other, not on top of the grid and other lines, and can be denser. */
export const stackFill = (color: string): string => withAlpha(color, 0.34);
