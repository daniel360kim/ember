import { useMemo, useRef, useSyncExternalStore, type ReactNode } from "react";
import type { ChartHeight } from "@studio/charts/ChartFrame";
import { shownUnit, type LineSeries } from "@studio/charts/data";
import { LineChart } from "@studio/charts/LineChart";
import { toCsv } from "@studio/charts/export";
import type { Limit, Marker } from "@studio/charts/look";
import { ChartSync } from "@studio/charts/sync";
import type { Playback } from "@studio/playback";
import { download, slug, useSize } from "@studio/lib/dom";
import { DownloadIcon, IconButton, Menu, Segmented, useCommands } from "@studio/ui";
import type { Phase } from "../api/types";
import { useBoard } from "../live";
import { tables } from "../live/store";
import { firstAt, type Columns } from "../live/table";
import styles from "./chart.module.css";
import { rangeOf, useViewState, useZoom, WINDOWS, type ChartView } from "./chartview";
import { QUANTITIES, unitOf, type QuantityName } from "./format";
import { PHASES } from "./phases";
import { thin } from "./thin";

export interface ChartLine {
  /** Name of a column of the table. */
  column: string;
  label: string;
  /** Lines of different quantities get panes of their own. */
  of: QuantityName;
  color?: string;
  dashed?: boolean;
}

interface Common {
  title: string;
  /** Outside the component or memoized: a new array means new data. */
  lines: readonly ChartLine[];
  height?: ChartHeight;
  /** The least that the y axis shows, by quantity, so that noise does not fill the picture: `{ angle: [0, 10] }`. */
  least?: Partial<Record<QuantityName, readonly [number, number]>>;
  /** Horizontal lines. */
  limits?: Limit[];
  /** Vertical lines at the beginning of each phase. Give `NO_PHASES` to leave them out. */
  phases?: readonly { phase: Phase; t: number }[];
  /** Writes the names of the phases above the picture. Where charts lie below each other, once is enough. */
  phaseNames?: boolean;
  /** Buttons in the header. */
  actions?: ReactNode;
}

export const NO_PHASES: readonly { phase: Phase; t: number }[] = [];
const NO_LIMITS: Limit[] = [];

const markersOf = (phases: readonly { phase: Phase; t: number }[], named: boolean): Marker[] =>
  phases.filter((p) => p.phase !== "IDLE").map((p) => ({ x: p.t, label: named ? PHASES[p.phase].word : "" }));

/** One digit more than elsewhere. The legend would show even more, and those only flicker. */
function rounded(values: ArrayLike<number>, of: QuantityName): Float32Array {
  const scale = 10 ** (QUANTITIES[of].decimals + 1);
  return Float32Array.from(values, (v) => Math.round(v * scale) / scale);
}

/** Another flight, drawn over the first one with a line of its own for each of `lines`. Its times have to fit those of the first. */
export interface Beside {
  flight: Columns;
  label: string;
  color: string;
}

interface TimeChartProps extends Common {
  source: Columns;
  beside?: Beside | null;
  xLabel?: string;
  /** Changes with the rows of `source`. */
  version: number;
  range: [number, number] | null;
  sync: ChartSync;
  playback?: Playback;
  live?: boolean;
}

/** A LineChart that is given no more points than it can show. */
function TimeChart({ title, lines, height, least, limits = NO_LIMITS, phases = NO_PHASES, phaseNames = true, actions, source, beside = null, xLabel = "Time (s)", version, range, sync, playback, live }: TimeChartProps) {
  const box = useRef<HTMLDivElement>(null);
  const size = useSize(box);
  const pixels = Math.max(100, size?.width ?? 800);
  const [from, to] = range ?? [-Infinity, Infinity];
  const { x, series } = useMemo(() => {
    const drawn = (columns: Columns, more: (line: ChartLine) => Partial<LineSeries>) => {
      const present = lines.flatMap((line) => {
        const values = columns.column(line.column);
        return values ? [{ line, values }] : [];
      });
      const t = columns.column("t") ?? [];
      const [start, end] = [Math.max(from, t[0] ?? 0), Math.min(to, t[t.length - 1] ?? 0)];
      const thinned = thin(t, present.map((p) => p.values), start, end, pixels);
      return {
        t: thinned.t,
        series: present.map(({ line }, i): LineSeries => ({
          id: line.column, label: line.label, y: rounded(thinned.columns[i]!, line.of), unit: unitOf(line.of), color: line.color, dashed: line.dashed, ...more(line),
        })),
      };
    };
    const own = drawn(source, () => ({}));
    if (!beside) return { x: own.t, series: own.series };
    const other = drawn(beside.flight, (line) => ({ id: `${line.column} beside`, label: beside.label, color: beside.color }));
    return { x: own.t, series: [...own.series, ...other.series.map((line) => ({ ...line, x: other.t }))] };
  }, [source, beside, version, lines, from, to, pixels]);

  // The legend shows the newest values, but twice a second: digits that change faster cannot be read.
  const last = x.length > 0 ? x[x.length - 1]! : null;
  const readAt = live && last !== null ? Math.floor(last * 2) / 2 : null;

  const markers = useMemo(() => markersOf(phases, phaseNames), [phases, phaseNames]);
  const yRange = useMemo(() => {
    if (!least) return undefined;
    const ranges = new Map<string, [number | null, number | null]>();
    for (const [of, [low, high]] of Object.entries(least) as [QuantityName, readonly [number, number]][]) {
      const unit = shownUnit(unitOf(of));
      let [min, max] = [Infinity, -Infinity];
      for (const s of series) {
        if (shownUnit(s.unit) !== unit) continue;
        for (let i = 0; i < s.y.length; i++) {
          const v = s.y[i]!;
          if (v < min) min = v;
          if (v > max) max = v;
        }
      }
      ranges.set(unit, [min >= low ? low : null, max <= high ? high : null]);
    }
    return (unit: string) => ranges.get(unit);
  }, [least, series]);

  return (
    <div ref={box} className={styles.chart} data-fill={height === "fill" || undefined} data-live={live || undefined}>
      <LineChart
        title={title} x={x} xLabel={xLabel} series={series} height={height} xRange={range ?? undefined} yRange={yRange} markers={markers} limits={limits} sync={sync} playback={playback} readAt={readAt} actions={actions}
      />
    </div>
  );
}

interface LiveChartProps extends Common {
  table?: "fast" | "slow";
  /** From `useChartView`, shared by the charts of a page. */
  view: ChartView;
  /** Pictures per second at most. */
  hz?: number;
}

/** Every row of these lines between two times. The picture has only as many as it can show, so its own export would leave some out. */
export function csvOf(source: Columns, lines: readonly ChartLine[], from: number, to: number): string {
  const t = source.column("t") ?? [];
  const [start, end] = [firstAt(t, from), firstAt(t, to)];
  const rows = Array.from({ length: Math.min(end + 1, t.length) - start }, (_, i) => start + i).filter((row) => t[row]! <= to);
  // The digits that a 32 bit number has, and nothing where the data have a gap.
  const values = (name: string) => {
    const column = source.column(name);
    return rows.map((row) => (Number.isFinite(column?.[row]) ? Number(column![row]!.toPrecision(7)) : null));
  };
  const unit = (of: QuantityName) => (QUANTITIES[of].unit ? ` (${QUANTITIES[of].unit})` : "");
  return toCsv({ headers: ["Time (s)", ...lines.map((l) => `${l.label}${unit(l.of)}`)], columns: [rows.map((row) => Math.round(t[row]! * 1000) / 1000), ...lines.map((l) => values(l.column))] });
}

/** Charts that show more time than this, s, are drawn less often. */
const SLOW = 400;

/** Columns of a live table over a window of time that moves on, or stands still while more is recorded. Drag to zoom, double click to go back. */
export function LiveChart({ table = "fast", view, hz = 15, phases, ...props }: LiveChartProps) {
  const source = tables[table];
  const state = useViewState(view);
  const zoom = useZoom(view);
  const own = useBoard((b) => b.phases);
  const times = source.column("t")!;
  const newest = times.at(-1) ?? 0;
  const range = rangeOf(state, zoom, times[0] ?? 0, newest);
  // A picture that stands still has no use for new rows once it is full.
  const still = (zoom !== null || state.held !== null) && range[1] <= newest;
  // Over a long time a pixel stands for seconds, and drawing it often shows nothing new.
  const often = range[1] - range[0] > SLOW ? Math.min(hz, 4) : hz;
  const save = (from: number, to: number) => download(csvOf(source as Columns, props.lines, from, to), `${slug(props.title)}.csv`);
  const saving = (
    <Menu
      align="end" trigger={<IconButton icon={DownloadIcon} label={`Save ${props.title.toLowerCase()} as a table`} size="sm" />}
      items={[
        { label: "What is in sight (CSV)", disabled: source.length === 0, onSelect: () => save(...rangeOf(view.store.getState(), view.sync.store.getState().range, source.column("t")![0] ?? 0, source.column("t")!.at(-1) ?? 0)) },
        { label: "Everything since connecting (CSV)", disabled: source.length === 0, onSelect: () => save(-Infinity, Infinity) },
      ]}
    />
  );
  const version = useSyncExternalStore(source.pulse.at(often), () => (still && source.length > 0 ? -1 : source.version));
  return <TimeChart {...props} live source={source as Columns} version={version} range={source.length ? range : null} sync={view.sync} phases={phases ?? own ?? NO_PHASES} actions={<>{props.actions}{saving}</>} />;
}

interface FlightChartProps extends Common {
  /** From `flightColumns`. */
  flight: Columns;
  sync?: ChartSync;
  playback?: Playback;
  /** The part of the flight in sight while nobody has zoomed. By default all of it. */
  span?: [number, number];
  /** Memoized: another flight to compare with. */
  beside?: Beside | null;
  /** What the times count from: "Time since launch (s)". */
  xLabel?: string;
}

/** The same for a recorded flight, with a line at the time of the playback. */
export function FlightChart({ flight, sync, playback, span, ...props }: FlightChartProps) {
  const own = useRef<ChartSync>(null);
  const used = sync ?? (own.current ??= new ChartSync());
  const zoom = useSyncExternalStore(used.store.subscribe, () => used.store.getState().range);
  return <TimeChart {...props} source={flight} version={0} range={zoom ?? span ?? null} sync={used} playback={playback} />;
}

/** How much time the charts of a view show, and whether they follow. */
export function ChartControls({ view }: { view: ChartView }) {
  const { window, held } = useViewState(view);
  const zoomed = useZoom(view) !== null;
  const following = held === null && !zoomed;
  const hold = () => view.hold(tables.fast.column("t")!.at(-1) ?? 0);
  useCommands([
    { id: "charts.hold", section: "Charts", title: following ? "Hold the charts" : "Let the charts follow", keywords: "pause freeze live", keys: "h", run: () => (following ? hold() : view.follow()) },
  ]);
  return (
    <div className={styles.controls}>
      <Segmented label="Time shown" size="sm" value={window ?? 0} options={WINDOWS} onChange={(value) => view.setWindow(value || null)} />
      <Segmented
        label="Follow or hold" size="sm" value={following ? "follow" : "hold"} onChange={(value) => (value === "follow" ? view.follow() : hold())}
        options={[
          { value: "follow", label: "Follow", hint: "The newest values are always in sight" },
          { value: "hold", label: "Hold", hint: "The picture stands still. Nothing is lost meanwhile." },
        ]}
      />
    </div>
  );
}
