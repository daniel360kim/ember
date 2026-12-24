import { Fragment, useCallback, useMemo, useRef, useState, useSyncExternalStore, type ReactNode } from "react";
import type uPlot from "uplot";
import { formatNumber, NO_VALUE } from "../lib/format";
import { SERIES } from "../lib/theme";
import { displayUnit, type UnitMeta } from "../lib/units";
import type { Playback } from "../playback/playback";
import { ChartFrame, LegendEntry, type ChartHeight } from "./ChartFrame";
import styles from "./charts.module.css";
import { panesOf, readableStep, shownUnit, valueAt, type LineSeries } from "./data";
import { toImage, toTable } from "./export";
import type { Limit, Marker, Span } from "./look";
import { Plot } from "./Plot";
import { ChartSync } from "./sync";

export interface LineChartProps {
  title: string;
  /** Ascending; stored units equal drawn units on the x axis. */
  x: ArrayLike<number>;
  /** Name of the x axis with its unit: "Time (s)". */
  xLabel: string;
  series: LineSeries[];
  height?: ChartHeight;
  /** Logarithmic x axis, for frequencies. */
  xLog?: boolean;
  /** Starts with a logarithmic y axis; the reader can switch. */
  yLog?: boolean;
  /** Fixed limits. By default the axes follow the data. Panes can have limits of their own, by the label of their unit. */
  xRange?: [number, number];
  yRange?: YRange | ((unit: string) => YRange | undefined);
  /** Vertical lines, such as flight events. */
  markers?: Marker[];
  /** Horizontal lines, such as the gimbal limit. */
  limits?: Limit[];
  /** Dimension lines, such as the margin of a loop. */
  spans?: Span[];
  /** Shares cursor and zoom with other charts. */
  sync?: ChartSync;
  /** Shows the playback time, and moves it on a click. */
  playback?: Playback;
  /** The x at which the legend reads the values while the pointer is elsewhere; by default the last one. */
  readAt?: number | null;
  /** Shows only colours and values in the legend, where the page names the series elsewhere. */
  compactLegend?: boolean;
  /** Extra buttons in the header. */
  actions?: ReactNode;
}

type YRange = [number | null, number | null];

const NONE: never[] = [];

/**
 * Lines over a common x axis. Series with different units get panes of their own instead of
 * a second y axis. Drag to zoom (sideways, up and down, or a box), double-click to reset,
 * click a legend entry to hide a series.
 */
export function LineChart({
  title, x, xLabel, series, height = 220, xLog = false, yLog = false, xRange, yRange, markers = NONE, limits = NONE, spans = NONE, sync: shared, playback, readAt = null, compactLegend = false, actions,
}: LineChartProps) {
  const [ownSync] = useState(() => new ChartSync());
  const sync = shared ?? ownSync;
  const [log, setLog] = useState(yLog);
  const [off, setOff] = useState<ReadonlySet<string>>(new Set());
  const zoomed = useSyncExternalStore(sync.store.subscribe, () => sync.store.getState().range !== null);

  const panes = useMemo(
    () => {
      const inPane = <T extends { unit?: UnitMeta }>(lines: T[], unit: string) => lines.filter((l) => !l.unit || shownUnit(l.unit) === unit);
      return panesOf(series).map((pane) => ({ ...pane, limits: inPane(limits, pane.unit), spans: inPane(spans, pane.unit) }));
    },
    [series, limits, spans],
  );
  const colors = useMemo(() => Object.fromEntries(series.map((s, i) => [s.id, s.color ?? SERIES[i % SERIES.length]!])), [series]);
  const plots = useRef(new Map<string, uPlot>());
  const hidden = useMemo(() => new Set(series.filter((s) => off.has(s.behind ?? s.id)).map((s) => s.id)), [series, off]);
  const shown = series.filter((s) => !hidden.has(s.id));

  const toggle = (id: string) => {
    const next = new Set(off);
    if (!next.delete(id)) next.add(id);
    setOff(next);
  };
  const isolate = (id: string) => {
    const others = series.filter((s) => s.id !== id).map((s) => s.id);
    setOff(others.every((o) => hidden.has(o)) && !hidden.has(id) ? new Set() : new Set(others));
  };
  const named = series.filter((s) => !s.behind);
  // The title says what a single line is; its colour and name would only repeat it.
  const alone = named.length === 1 && !named[0]!.band;
  const legend = (entries: LineSeries[]) => (
    <Legend
      x={x}
      series={entries.filter((s) => !s.behind)}
      colors={colors}
      hidden={hidden}
      sync={sync}
      playback={playback}
      readAt={readAt}
      style={alone ? "value" : compactLegend ? "compact" : "full"}
      exact={log}
      onToggle={toggle}
      onIsolate={isolate}
    />
  );
  return (
    <ChartFrame
      title={title}
      unit={panes[0]?.unit}
      height={height}
      legend={legend(panes[0]?.series ?? [])}
      actions={actions}
      onResetZoom={zoomed ? () => sync.setRange(null) : null}
      empty={panes.length === 0}
      options={[{ label: "Logarithmic scale", checked: log, onSelect: () => setLog(!log) }]}
      table={() => toTable(xLabel, x, shown)}
      image={() => toImage(title, xLabel, shown.map((s) => ({ label: axisLabel(s.label, s.unit), color: colors[s.id]!, dashed: s.dashed, dot: s.kind === "points" })), panes.map((p) => plots.current.get(p.unit)!))}
    >
      {panes.map((pane, i) => (
        <Fragment key={pane.unit}>
          {i > 0 && (
            <div className={styles.paneLegend}>
              <span className={styles.paneUnit}>{pane.unit || "no unit"}</span>
              <div className={styles.legend}>{legend(pane.series)}</div>
            </div>
          )}
          <Plot
            x={x}
            series={pane.series}
            colors={colors}
            hidden={hidden}
            xLabel={xLabel}
            xLog={xLog}
            yLog={log}
            xRange={xRange}
            yRange={typeof yRange === "function" ? yRange(pane.unit) : yRange}
            markers={markers}
            limits={pane.limits}
            spans={pane.spans}
            markerLabels={i === 0 && markers.some((m) => m.label)}
            showXAxis={i === panes.length - 1}
            sync={sync}
            playback={playback}
            label={`${title}, ${pane.series.map((s) => s.label).join(", ")}`}
            onPlot={(plot) => void (plot ? plots.current.set(pane.unit, plot) : plots.current.delete(pane.unit))}
          />
        </Fragment>
      ))}
      {panes.length === 0 && (
        <div className={styles.plot}>
          <span className={styles.nothing}>No data yet</span>
        </div>
      )}
    </ChartFrame>
  );
}

interface LegendProps {
  x: ArrayLike<number>;
  series: LineSeries[];
  colors: Record<string, string>;
  hidden: ReadonlySet<string>;
  sync: ChartSync;
  playback?: Playback;
  readAt: number | null;
  style: "full" | "compact" | "value";
  /** Prints small values in full: on a logarithmic axis they count as much as large ones. */
  exact: boolean;
  onToggle: (id: string) => void;
  onIsolate: (id: string) => void;
}

/** Names and values: at the pointer, else at the playback time, else at `readAt`, else the last ones. */
function Legend({ x, series, colors, hidden, sync, playback, readAt, style, exact, onToggle, onIsolate }: LegendProps) {
  const subscribe = useCallback(
    (notify: () => void) => {
      const stops = [sync.store.subscribe(notify), playback?.onTime(notify)];
      return () => stops.forEach((stop) => stop?.());
    },
    [sync, playback],
  );
  const at = useSyncExternalStore(subscribe, () => sync.store.getState().hover ?? playback?.time ?? readAt);
  const step = useMemo(() => (exact ? 0 : readableStep(series)), [series, exact]);
  const reading = (s: LineSeries): string => {
    const own = s.x ?? x;
    const value = valueAt(s, x, at ?? own[own.length - 1] ?? 0);
    if (value === null) return NO_VALUE;
    const drawn = value * displayUnit(s.unit ?? {}).scale;
    return formatNumber(step > 0 ? Math.round(drawn / step) * step : drawn, 4);
  };
  if (style === "value") return <span className={`num ${styles.entry} ${styles.reading}`}>{reading(series[0]!)}</span>;
  return series.map((s) => (
    <LegendEntry
      key={s.id}
      compact={style === "compact" || s.unnamed}
      label={s.band?.label ? `${s.label}, ${s.band.label}` : s.label}
      color={colors[s.id]!}
      shape={s.kind === "points" ? "dot" : s.kind === "bars" || s.above ? "bar" : "line"}
      dashed={s.dashed}
      reading={reading(s)}
      shown={!hidden.has(s.id)}
      onToggle={() => onToggle(s.id)}
      onIsolate={() => onIsolate(s.id)}
    />
  ));
}

/** "Time (s)": the name of an axis with the unit people see. */
export function axisLabel(name: string, unit: UnitMeta = {}): string {
  const text = shownUnit(unit);
  return text ? `${name} (${text})` : name;
}
