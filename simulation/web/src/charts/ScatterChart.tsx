import { useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent, type MouseEvent, type ReactNode } from "react";
import uPlot from "uplot";
import { colormap, scaleColor, type ColorScale } from "../lib/color";
import { useLatest, useSize } from "../lib/dom";
import { formatNumber } from "../lib/format";
import { SERIES, theme, withAlpha } from "../lib/theme";
import { displayUnit, type UnitMeta } from "../lib/units";
import { ChartFrame, LegendEntry, type ChartHeight } from "./ChartFrame";
import styles from "./charts.module.css";
import { toImage, type Table } from "./export";
import { padded, RIGHT, scale, xAxis, yAxis } from "./look";
import { isArrow, placeOf, pointAt, pointTowards, type Place, type Point } from "./points";

export interface ScatterGroup {
  id: string;
  label: string;
  /** Stored values, SI. */
  x: ArrayLike<number>;
  y: ArrayLike<number>;
  color?: string;
  /** Leaves the name to the tooltip of the legend, where the page shows it next to the same colour elsewhere. */
  unnamed?: boolean;
  /** Colours every point by a third quantity instead. */
  value?: { data: ArrayLike<number>; scale: ColorScale; label: string; unit?: UnitMeta };
  marker?: "dot" | "cross";
}

/** A line drawn under the points: a confidence ellipse, a unit circle, a locus. */
export interface ScatterCurve {
  x: ArrayLike<number>;
  y: ArrayLike<number>;
  label: string;
  color?: string;
  dashed?: boolean;
}

interface ScatterChartProps {
  title: string;
  /** At most three groups: more colours cannot be told apart reliably when points mix. */
  groups: ScatterGroup[];
  curves?: ScatterCurve[];
  xLabel: string;
  yLabel: string;
  xUnit?: UnitMeta;
  yUnit?: UnitMeta;
  /** Same scale on both axes, for maps and pole plots. */
  equal?: boolean;
  height?: ChartHeight;
  /** With it, points can be picked by a click, or with the arrow keys and Enter. */
  onPick?: (group: string, index: number) => void;
  actions?: ReactNode;
}

/** The point under the pointer or the one that the arrow keys have reached, and where it is drawn, px. */
interface Hit extends Point {
  left: number;
  top: number;
}

const NONE: never[] = [];
/** How close the pointer has to come to a point, px. */
const REACH = 18;
/** px at the top of the plot that the name of its y axis takes. */
const LABEL = 20;

/** Points in a plane. The nearest point answers the pointer, so nobody has to hit a dot exactly. */
export function ScatterChart(props: ScatterChartProps) {
  const { title, groups, curves = NONE, xLabel, yLabel, xUnit = {}, yUnit = {}, equal = false, height = 260, onPick, actions } = props;
  const host = useRef<HTMLDivElement>(null);
  const plot = useRef<uPlot | null>(null);
  const size = useSize(host);
  const [hidden, setHidden] = useState<ReadonlySet<string>>(new Set());
  const [hit, setHit] = useState<Hit | null>(null);
  /** The last point that was hit. Arrow keys go on from there, also when the points have been grouped anew. */
  const place = useRef<Place | null>(null);
  const [zoom, setZoom] = useState<{ x: [number, number]; y: [number, number] } | null>(null);

  const sx = displayUnit(xUnit).scale;
  const sy = displayUnit(yUnit).scale;
  const shown = useMemo(() => groups.filter((g) => !hidden.has(g.id)), [groups, hidden]);
  const color = (g: ScatterGroup) => g.color ?? SERIES[groups.indexOf(g) % SERIES.length]!;
  const extent = useMemo(() => limitsOf([...shown, ...curves], sx, sy), [shown, curves, sx, sy]);
  const state = useLatest({ shown, curves, zoom, extent, sx, sy, equal, color });

  useLayoutEffect(() => {
    if (!size) return;
    const limits = (self: uPlot): { x: [number, number]; y: [number, number] } => {
      const { zoom: z, extent: e, equal: same } = state.current;
      if (z) return z;
      const x = padded(e.x[0], e.x[1], false) as [number, number];
      const y = padded(e.y[0], e.y[1], false) as [number, number];
      if (!self.bbox?.width) return { x, y };
      if (!same) return { x, y: [y[0], y[1] + ((y[1] - y[0]) * LABEL) / Math.max(2 * LABEL, self.bbox.height / devicePixelRatio - LABEL)] };
      // Widen the axis that has pixels to spare.
      const perPixel = Math.max((x[1] - x[0]) / self.bbox.width, (y[1] - y[0]) / self.bbox.height);
      const widen = ([a, b]: [number, number], pixels: number): [number, number] => [(a + b - perPixel * pixels) / 2, (a + b + perPixel * pixels) / 2];
      return { x: widen(x, self.bbox.width), y: widen(y, self.bbox.height) };
    };
    const u = new uPlot(
      {
        ...size,
        padding: [8, RIGHT, 0, 0],
        legend: { show: false },
        series: [{}, { scale: "y", paths: () => null, points: { show: false } }],
        axes: [xAxis(false, xLabel), yAxis(false)],
        scales: { x: scale(false, (self) => limits(self).x), y: scale(false, (self) => limits(self).y) },
        cursor: { x: false, y: false, points: { show: false }, drag: { x: true, y: true, dist: 6, setScale: false }, bind: { dblclick: () => () => (setZoom(null), null) } },
        hooks: {
          draw: [(self) => draw(self, state.current)],
          setSelect: [
            (self) => {
              const { left, top, width, height: tall } = self.select;
              if (width < 4 || tall < 4) return;
              self.setSelect({ left: 0, top: 0, width: 0, height: 0 }, false);
              setHit(null);
              setZoom({ x: [self.posToVal(left, "x"), self.posToVal(left + width, "x")], y: [self.posToVal(top + tall, "y"), self.posToVal(top, "y")] });
            },
          ],
        },
      },
      [[0, 1], [0, 1]],
      host.current!,
    );
    plot.current = u;
    u.setScale("x", { min: 0, max: 1 }); // once more, now that the size of the plot is known
    return () => {
      plot.current = null;
      u.destroy();
    };
  }, [size, state, xLabel]);

  const at = (point: Point | null): Hit | null => {
    const u = plot.current;
    if (!u || !point) return null;
    place.current = placeOf(point);
    return { ...point, left: u.valToPos(place.current.x * sx, "x") + u.over.offsetLeft, top: u.valToPos(place.current.y * sy, "y") + u.over.offsetTop };
  };

  useEffect(() => {
    plot.current?.batch((u: uPlot) => u.setScale("x", { min: 0, max: 1 })); // the limits come from `limits`; this only makes uPlot ask again, and at once
    setHit(document.activeElement === host.current && place.current ? at(pointAt(shown, place.current)) : null);
  }, [shown, curves, zoom, extent, equal]);

  const nearest = (event: MouseEvent): Hit | null => {
    const u = plot.current;
    if (!u) return null;
    const box = u.over.getBoundingClientRect();
    const px = event.clientX - box.left;
    const py = event.clientY - box.top;
    let best: Point | null = null;
    let reach = REACH ** 2;
    for (const group of shown) {
      for (let i = 0; i < group.x.length; i++) {
        const left = u.valToPos(group.x[i]! * sx, "x");
        const top = u.valToPos(group.y[i]! * sy, "y");
        const d = (left - px) ** 2 + (top - py) ** 2;
        if (d < reach) {
          reach = d;
          best = { group, index: i };
        }
      }
    }
    return at(best);
  };

  /** Where the keyboard begins: at the last point that was hit, or at the one that is drawn on top of all others. */
  const begin = () => {
    const [last] = shown.filter((g) => g.x.length > 0).slice(-1);
    setHit(at((place.current && pointAt(shown, place.current)) ?? (last ? { group: last, index: last.x.length - 1 } : null)));
  };
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key === "Escape") setHit(null);
    if (event.key === "Enter" && hit) onPick!(hit.group.id, hit.index);
    if (!isArrow(event.key)) return;
    event.preventDefault();
    if (!hit) return begin();
    const { x, y } = plot.current!.scales as Record<"x" | "y", { min: number; max: number }>;
    const inView = (p: Place) => p.x * sx >= x.min && p.x * sx <= x.max && p.y * sy >= y.min && p.y * sy <= y.max;
    setHit(at(pointTowards(event.key, shown, placeOf(hit), inView)) ?? hit);
  };

  const toggle = (id: string) => {
    const next = new Set(hidden);
    if (!next.delete(id)) next.add(id);
    setHidden(next);
  };
  const colored = groups.find((g) => g.value)?.value;
  const inUnit = (value: number) => value * displayUnit(colored?.unit ?? {}).scale;

  /** One column of y values per group, so that a point still says which one it belongs to. */
  const table = (): Table => {
    const column = (value: (g: ScatterGroup, i: number) => number | null) => shown.flatMap((g) => Array.from(g.x, (_, i) => value(g, i)));
    const named = shown.length > 1;
    return {
      headers: [xLabel, ...shown.map((g) => (named ? `${yLabel}, ${g.label}` : yLabel)), ...(colored ? [colored.label] : [])],
      columns: [
        column((g, i) => g.x[i]! * sx),
        ...shown.map((only) => column((g, i) => (g === only ? g.y[i]! * sy : null))),
        ...(colored ? [column((g, i) => (g.value ? inUnit(g.value.data[i]!) : null))] : []),
      ],
    };
  };
  const image = () =>
    toImage(
      `${title}: ${yLabel}`,
      xLabel,
      [
        ...(groups.length > 1 ? shown.filter((g) => !g.value).map((g) => ({ label: g.label, color: color(g) })) : []),
        ...curves.map((c) => ({ label: c.label, color: c.color ?? theme.textDim, dashed: c.dashed })),
        ...(colored ? [{ label: `${colored.label}, ${formatNumber(inUnit(colored.scale.min), 3)} to ${formatNumber(inUnit(colored.scale.max), 3)}`, map: colored.scale.map }] : []),
      ],
      [plot.current!],
    );
  return (
    <ChartFrame
      title={title}
      height={height}
      actions={actions}
      onResetZoom={zoom ? () => setZoom(null) : null}
      legend={
        <>
          {groups.length > 1 && groups.map((g) => <LegendEntry key={g.id} label={g.label} compact={g.unnamed} shape="dot" color={color(g)} shown={!hidden.has(g.id)} onToggle={() => toggle(g.id)} />)}
          {curves.map((c) => <LegendEntry key={c.label} label={c.label} color={c.color ?? theme.textDim} dashed={c.dashed} />)}
          {colored && (
            <span className={styles.entry}>
              {colored.label}
              <span className="num">{formatNumber(inUnit(colored.scale.min), 3)}</span>
              <span style={{ width: 72, height: 8, borderRadius: 2, background: colormap(colored.scale.map).gradient() }} />
              <span className="num">{formatNumber(inUnit(colored.scale.max), 3)}</span>
            </span>
          )}
        </>
      }
      empty={extent.x[0] === null}
      table={table}
      image={image}
    >
      <div
        ref={host}
        className={styles.plot}
        role={onPick ? "application" : "img"}
        aria-label={`${title}: ${yLabel} against ${xLabel}${onPick ? ". Arrow keys go from point to point, Enter picks one." : ""}`}
        tabIndex={onPick && 0}
        style={{ cursor: hit && onPick ? "pointer" : undefined }}
        onMouseMove={(event) => setHit(nearest(event))}
        onMouseLeave={() => setHit(null)}
        onClick={() => hit && onPick?.(hit.group.id, hit.index)}
        onKeyDown={onPick && onKeyDown}
        onFocus={onPick && ((event) => event.currentTarget.matches(":focus-visible") && begin())}
        onBlur={onPick && (() => setHit(null))}
      >
        <span className={styles.xLabel}>{xLabel}</span>
        <span className={styles.yLabel}>{yLabel}</span>
        {hit && <span className={styles.point} style={{ transform: `translate(${hit.left}px, ${hit.top}px)` }} />}
        <div aria-live="polite">{hit && <PointTip hit={hit} props={props} flip={size !== null && hit.left > size.width - 200} />}</div>
        {extent.x[0] === null && <span className={styles.nothing}>No data yet</span>}
      </div>
    </ChartFrame>
  );
}

function PointTip({ hit: { group, index, left, top }, props, flip }: { hit: Hit; props: ScatterChartProps; flip: boolean }) {
  const { xLabel, yLabel, xUnit = {}, yUnit = {}, groups } = props;
  const row = (label: string, value: number, unit: UnitMeta) => (
    <>
      <dt>{label}</dt>
      <dd className="num">{formatNumber(value * displayUnit(unit).scale)}</dd>
    </>
  );
  return (
    <div className={styles.pointTip} style={{ transform: `translate(${left + (flip ? -14 : 14)}px, ${Math.max(0, top - 12)}px)${flip ? " translateX(-100%)" : ""}` }}>
      {groups.length > 1 && <div>{group.label}</div>}
      <dl>
        {row(xLabel, group.x[index]!, xUnit)}
        {row(yLabel, group.y[index]!, yUnit)}
        {group.value && row(group.value.label, group.value.data[index]!, group.value.unit ?? {})}
      </dl>
    </div>
  );
}

type Extent = [number, number] | [null, null];

function limitsOf(items: readonly { x: ArrayLike<number>; y: ArrayLike<number> }[], sx: number, sy: number): { x: Extent; y: Extent } {
  const range = (axis: "x" | "y", factor: number): Extent => {
    let min = Infinity;
    let max = -Infinity;
    for (const item of items) {
      for (let i = 0; i < item[axis].length; i++) {
        const v = item[axis][i]! * factor;
        if (v < min) min = v;
        if (v > max) max = v;
      }
    }
    return min > max ? [null, null] : [min, max];
  };
  return { x: range("x", sx), y: range("y", sy) };
}

interface Drawing {
  shown: ScatterGroup[];
  curves: readonly ScatterCurve[];
  sx: number;
  sy: number;
  color: (group: ScatterGroup) => string;
}

function draw(u: uPlot, { shown, curves, sx, sy, color }: Drawing): void {
  const { ctx, bbox } = u;
  const ratio = devicePixelRatio;
  ctx.save();
  ctx.beginPath();
  ctx.rect(bbox.left, bbox.top, bbox.width, bbox.height);
  ctx.clip();
  for (const curve of curves) {
    ctx.beginPath();
    for (let i = 0; i < curve.x.length; i++) ctx.lineTo(u.valToPos(curve.x[i]! * sx, "x", true), u.valToPos(curve.y[i]! * sy, "y", true));
    ctx.setLineDash(curve.dashed ? [5 * ratio, 3 * ratio] : []);
    ctx.lineWidth = 1.25 * ratio;
    ctx.strokeStyle = curve.color ?? theme.textDim;
    ctx.stroke();
  }
  ctx.setLineDash([]);
  for (const group of shown) {
    // Many points overlap: smaller and translucent, so that density shows.
    const dense = group.x.length > 400;
    const radius = (dense ? 2.5 : 4) * ratio;
    const plain = withAlpha(color(group), dense ? 0.55 : 0.9);
    ctx.lineWidth = 1.75 * ratio;
    for (let i = 0; i < group.x.length; i++) {
      const x = u.valToPos(group.x[i]! * sx, "x", true);
      const y = u.valToPos(group.y[i]! * sy, "y", true);
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      const fill = group.value ? `rgb(${scaleColor(group.value.scale, group.value.data[i]!).map((c) => Math.round(c * 255)).join(" ")})` : plain;
      ctx.beginPath();
      if (group.marker === "cross") {
        ctx.moveTo(x - radius, y - radius);
        ctx.lineTo(x + radius, y + radius);
        ctx.moveTo(x + radius, y - radius);
        ctx.lineTo(x - radius, y + radius);
        ctx.strokeStyle = fill;
        ctx.stroke();
        continue;
      }
      if (!dense) {
        ctx.arc(x, y, radius + 1.5 * ratio, 0, 2 * Math.PI);
        ctx.fillStyle = theme.bg; // a ring that keeps touching points apart
        ctx.fill();
        ctx.beginPath();
      }
      ctx.arc(x, y, radius, 0, 2 * Math.PI);
      ctx.fillStyle = fill;
      ctx.fill();
    }
  }
  ctx.restore();
}
