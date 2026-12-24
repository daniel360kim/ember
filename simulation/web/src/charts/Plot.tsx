import { useEffect, useLayoutEffect, useMemo, useRef, type KeyboardEvent } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import { formatNumber } from "../lib/format";
import { useLatest, useSize } from "../lib/dom";
import { theme } from "../lib/theme";
import { displayUnit } from "../lib/units";
import type { Playback } from "../playback/playback";
import styles from "./charts.module.css";
import { alignPane, columnsOf, type LineSeries } from "./data";
import { bandEdge, bandFill, drawLimits, drawMarkers, drawSpans, lineOptions, padded, RIGHT, scale, stackFill, stepsOfData, xAxis, yAxis, type Limit, type Marker, type Span } from "./plot";
import type { ChartSync } from "./sync";

export interface PlotProps {
  x: ArrayLike<number>;
  /** All series of the pane; they share a display unit. */
  series: LineSeries[];
  colors: Record<string, string>;
  hidden: ReadonlySet<string>;
  xLabel: string;
  xLog: boolean;
  yLog: boolean;
  xRange?: [number, number];
  yRange?: [number | null, number | null];
  markers: Marker[];
  limits: Limit[];
  spans?: Span[];
  /** Draws marker names above the plot. */
  markerLabels: boolean;
  showXAxis: boolean;
  sync: ChartSync;
  playback?: Playback;
  label: string;
  /** Hands out the canvas for the image export. */
  onPlot: (plot: uPlot | null) => void;
}

/** Pixels the pointer has to move while pressed to select a part of the chart. */
const DRAG = 6;

/** One uPlot instance: a pane of a chart. */
export function Plot(props: PlotProps) {
  const { x, series, colors, hidden, xLabel, xLog, yLog, xRange, yRange, markers, limits, spans, markerLabels, showXAxis, sync, playback, onPlot } = props;
  const host = useRef<HTMLDivElement>(null);
  const plot = useRef<uPlot | null>(null);
  const size = useSize(host);
  const latest = useLatest(props);
  /** Vertical zoom of this pane, in drawn units. The horizontal one is shared through `sync`. */
  const yZoom = useRef<[number, number] | null>(null);

  const data = useMemo(() => alignPane(x, series, yLog), [x, series, yLog]);
  const first = series[0]!;
  const { scale: unitScale } = displayUnit(first.unit ?? {});

  // Everything uPlot can only be told once. Data, size and zoom are updated in place.
  const structure = JSON.stringify([
    series.map((s) => [s.id, colors[s.id], s.dashed, s.kind, columnsOf(s), Boolean(s.above)]), xLog, yLog, showXAxis && xLabel, markerLabels, size !== null,
  ]);
  useLayoutEffect(() => {
    if (!size) return;
    const all: uPlot.Series[] = [{}];
    const bands: uPlot.Band[] = [];
    for (const s of series) {
      const at = all.length;
      all.push({ scale: "y", ...lineOptions(colors[s.id]!, s.dashed ?? false, s.kind) });
      if (columnsOf(s) === 1) continue;
      all.push({ scale: "y", ...bandEdge }, { scale: "y", ...bandEdge });
      bands.push({ series: [at + 2, at + 1], fill: (s.above ? stackFill : bandFill)(colors[s.id]!) });
    }
    const isEdge = all.map((s) => s.width === 0);
    const bars = first.kind === "bars";
    const references = (self: uPlot) => {
      drawMarkers(self, latest.current.markers, markerLabels, bars);
      drawLimits(self, latest.current.limits.map(({ y, label, side }) => ({ at: y * unitScale, label, side })));
    };

    const u = new uPlot(
      {
        ...size,
        padding: [markerLabels ? 16 : 6, RIGHT, showXAxis ? 0 : 6, 0],
        legend: { show: false },
        series: all,
        bands,
        axes: [xAxis(xLog, showXAxis ? xLabel : null, stepsOfData), yAxis(yLog)],
        scales: {
          x: scale(xLog, (_, min, max) => sync.store.getState().range ?? latest.current.xRange ?? (max > min ? [min, max] : [min - 0.5, min + 0.5])),
          y: scale(yLog, (_, min, max) => {
            if (yZoom.current) return yZoom.current;
            const { limits: lines, yRange: fixed } = latest.current;
            const [from, to] = [fixed?.[0], fixed?.[1]].map((v) => (v == null ? null : v * unitScale));
            // Everything in sight counts, so that nothing ends up on the edge.
            const shown = [min, max, from, to, ...lines.map((l) => l.y * unitScale)].filter((v) => v != null);
            const [low, high] = shown.length > 0 ? padded(Math.min(...shown), Math.max(...shown), yLog) : padded(null, null, yLog);
            return [from ?? low, to ?? high];
          }),
        },
        cursor: {
          y: false,
          // The line jumps from sample to sample, so that it stands where the shown values are.
          move: (self, left, top) => (left < 0 || !self.data[0].length ? [left, top] : [self.valToPos(self.data[0][self.posToIdx(left)]!, "x"), top]),
          hover: { prox: 16 },
          // uPlot compares the snapped start with the end as it is, takes every click for the end of a drag and keeps it to itself.
          drag: { x: true, y: true, uni: 24, dist: DRAG, setScale: false, click: () => {} },
          points: { size: (_, i) => (isEdge[i] || bars ? 0 : 7), width: 1.5, stroke: theme.bg, fill: (_, i) => all[i]!.stroke as string },
          bind: { dblclick: () => () => (resetZoom(), null) },
        },
        hooks: {
          // Behind lines, but in front of bars, which would hide them.
          drawAxes: bars ? [] : [references],
          draw: [
            (self) => {
              if (bars) references(self);
              drawSpans(self, (latest.current.spans ?? []).map((s) => ({ ...s, from: s.from * unitScale, to: s.to * unitScale })));
            },
          ],
          setCursor: [(self) => sync.setHover(self.cursor.left! >= 0 ? self.posToVal(self.cursor.left!, "x") : null, self)],
          setSelect: [
            (self) => {
              const { left, top, width, height } = self.select;
              if (width === 0 && height === 0) return;
              const box = self.over.getBoundingClientRect();
              // A selection as tall as the plot was dragged sideways and leaves the y axis alone, and vice versa.
              if (height < box.height - 1) yZoom.current = [self.posToVal(top + height, "y"), self.posToVal(top, "y")];
              const range: [number, number] | null = width < box.width - 1 ? [self.posToVal(left, "x"), self.posToVal(left + width, "x")] : sync.store.getState().range;
              self.setSelect({ left: 0, top: 0, width: 0, height: 0 }, false);
              sync.setRange(range ?? [self.scales.x!.min!, self.scales.x!.max!]);
            },
          ],
        },
      },
      data,
      host.current!,
    );
    function resetZoom() {
      yZoom.current = null;
      sync.setRange(null);
      rescale(u);
    }

    plot.current = u;
    onPlot(u);
    u.over.tabIndex = 0;
    u.over.setAttribute("role", "img");
    u.over.setAttribute("aria-label", latest.current.label);
    let pressed = { x: 0, y: 0 };
    u.over.addEventListener("mousedown", (event) => (pressed = event));
    u.over.addEventListener("click", (event) => {
      const dragged = Math.max(Math.abs(event.x - pressed.x), Math.abs(event.y - pressed.y)) >= DRAG;
      if (!dragged) latest.current.playback?.seek(u.posToVal(event.offsetX, "x"));
    });

    const stop = sync.store.subscribe((state, before) => {
      if (state.range !== before.range) {
        if (state.range === null) yZoom.current = null;
        rescale(u);
      }
      if (state.hover !== before.hover && state.source !== u) {
        u.setCursor({ left: state.hover === null ? -10 : u.valToPos(state.hover, "x"), top: 0 }, false);
      }
    });
    return () => {
      stop();
      onPlot(null);
      plot.current = null;
      u.destroy();
    };
    // `structure` stands for every prop read above; the rest is read through `latest`.
  }, [structure, sync]);

  useEffect(() => {
    if (plot.current && plot.current.data !== data) plot.current.setData(data);
  }, [data]);
  useEffect(() => {
    if (size && plot.current && (plot.current.width !== size.width || plot.current.height !== size.height)) plot.current.setSize(size);
  }, [size]);
  useEffect(() => {
    if (plot.current) rescale(plot.current);
  }, [xRange?.[0], xRange?.[1], yRange?.[0], yRange?.[1], markers, limits, spans]);
  useEffect(() => {
    const u = plot.current;
    if (!u) return;
    let i = 1;
    for (const s of series) {
      for (let k = 0; k < columnsOf(s); k++, i++) if (u.series[i]!.show !== !hidden.has(s.id)) u.setSeries(i, { show: !hidden.has(s.id) });
    }
  }, [hidden, series, structure]);

  const onKeyDown = (event: KeyboardEvent) => {
    const u = plot.current;
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (!u || !step) return;
    event.preventDefault();
    const from = sync.store.getState().hover ?? playback?.time ?? u.scales.x!.min!;
    const index = u.valToIdx(from) + step * (event.shiftKey ? 10 : 1);
    const next = u.data[0][Math.min(Math.max(index, 0), u.data[0].length - 1)];
    if (next === undefined) return;
    sync.setHover(next, null);
    playback?.seek(next);
  };

  return (
    <div ref={host} className={styles.plot} onKeyDown={onKeyDown}>
      {size && playback && <Playhead plot={plot} playback={playback} sync={sync} structure={structure} />}
      {size && showXAxis && (
        <>
          <span className={styles.xLabel}>{xLabel}</span>
          <XReading plot={plot} sync={sync} />
        </>
      )}
      {x.length === 0 && series.every((s) => !s.x?.length) && <span className={styles.nothing}>No data yet</span>}
    </div>
  );
}

/** Applies the current zoom, or the extent of the data when there is none. */
function rescale(u: uPlot): void {
  const xs = u.data[0];
  u.setScale("x", { min: xs[0] ?? 0, max: xs[xs.length - 1] ?? 1 });
}

type PlotRef = { readonly current: uPlot | null };

/** Offset of the plotting area inside the pane, in CSS pixels. */
const areaLeft = (u: uPlot): number => u.over.offsetLeft;

/** The line at the playback time. It moves without redrawing the canvas. */
function Playhead({ plot, playback, sync, structure }: { plot: PlotRef; playback: Playback; sync: ChartSync; structure: string }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const u = plot.current;
    if (!u) return;
    const element = ref.current!;
    const update = () => {
      const { min, max } = u.scales.x!;
      const visible = min != null && max != null && playback.time >= min && playback.time <= max;
      element.style.visibility = visible ? "visible" : "hidden";
      if (visible) {
        element.style.transform = `translateX(${areaLeft(u) + u.valToPos(playback.time, "x")}px)`;
        element.style.top = `${u.over.offsetTop}px`;
        element.style.height = `${u.over.offsetHeight}px`;
      }
    };
    update();
    u.hooks.draw = [...(u.hooks.draw ?? []), update]; // zoom, resize and new data move the axis
    const stops = [playback.onTime(update), sync.store.subscribe(update)];
    return () => {
      stops.forEach((stop) => stop());
      u.hooks.draw = u.hooks.draw!.filter((hook) => hook !== update);
    };
  }, [plot, playback, sync, structure]);
  return <div ref={ref} className={styles.playhead} />;
}

/** The x value under the cursor, on the axis. */
function XReading({ plot, sync }: { plot: PlotRef; sync: ChartSync }) {
  const ref = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    const element = ref.current!;
    const update = () => {
      const { hover } = sync.store.getState();
      const u = plot.current;
      element.style.visibility = u && hover !== null ? "visible" : "hidden";
      if (!u || hover === null) return;
      element.textContent = formatNumber(hover, 4);
      const half = element.offsetWidth / 2;
      const at = areaLeft(u) + u.valToPos(hover, "x");
      element.style.transform = `translateX(${Math.min(Math.max(at, half), u.width - half) - half}px)`;
    };
    update();
    return sync.store.subscribe(update);
  }, [plot, sync]);
  return <span ref={ref} className={styles.xReading} />;
}
