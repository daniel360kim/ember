import { useMemo, useRef, useState, type ReactNode } from "react";
import type uPlot from "uplot";
import { cx } from "../lib/dom";
import { formatNumber, plural } from "../lib/format";
import { SERIES } from "../lib/theme";
import { displayUnit, type UnitMeta } from "../lib/units";
import { ChartFrame, type ChartHeight } from "./ChartFrame";
import styles from "./charts.module.css";
import { histogram, shownUnit, type LineSeries } from "./data";
import { toImage } from "./export";
import { axisLabel } from "./LineChart";
import type { Marker } from "./look";
import { Plot } from "./Plot";
import { ChartSync, useHover } from "./sync";

interface HistogramProps {
  title: string;
  /** Stored values, SI. NaN is left out. */
  values: ArrayLike<number>;
  /** Name of the quantity on the x axis. */
  label: string;
  unit?: UnitMeta;
  color?: string;
  /** Vertical lines at stored values: nominal, mean, limits. */
  markers?: Marker[];
  height?: ChartHeight;
  /** Extra buttons in the header. */
  actions?: ReactNode;
}

const NONE: never[] = [];
const NOTHING: ReadonlySet<string> = new Set();
const FROM_ZERO: [number, null] = [0, null];

/** Distribution of one quantity over many flights. */
export function Histogram({ title, values, label, unit = {}, color = SERIES[0], markers = NONE, height = 200, actions }: HistogramProps) {
  const [sync] = useState(() => new ChartSync());
  const plot = useRef<uPlot | null>(null);
  const { scale } = displayUnit(unit);
  const { edges, counts } = useMemo(() => histogram(Array.from(values, (v) => v * scale)), [values, scale]);
  const centers = useMemo(() => counts.map((_, i) => (edges[i]! + edges[i + 1]!) / 2), [edges, counts]);
  const series = useMemo((): LineSeries[] => [{ id: "count", label: "Count", y: counts, kind: "bars" }], [counts]);
  const lines = useMemo(() => markers.map((m) => ({ ...m, x: m.x * scale })), [markers, scale]);
  const total = counts.reduce((a, b) => a + b, 0);
  const range = useMemo((): [number, number] => [edges[0] ?? 0, edges.at(-1) ?? 1], [edges]);
  return (
    <ChartFrame
      title={title}
      unit={shownUnit(unit)}
      height={height}
      actions={actions}
      empty={total === 0}
      legend={<BinReading sync={sync} edges={edges} counts={counts} total={total} />}
      table={() => ({ headers: [`${label}, from`, "to", "count"], columns: [edges.slice(0, -1), edges.slice(1), counts] })}
      image={() => toImage(title, axisLabel(label, unit), [], [plot.current!])}
    >
      <Plot
        x={centers}
        series={series}
        colors={{ count: color }}
        hidden={NOTHING}
        xLabel={axisLabel(label, unit)}
        xLog={false}
        yLog={false}
        xRange={range}
        yRange={FROM_ZERO}
        markers={lines}
        limits={NONE}
        markerLabels={lines.length > 0}
        showXAxis
        sync={sync}
        label={`${title}: ${plural(total, "value")}`}
        onPlot={(p) => void (plot.current = p)}
      />
    </ChartFrame>
  );
}

function BinReading({ sync, edges, counts, total }: { sync: ChartSync; edges: number[]; counts: number[]; total: number }) {
  const hover = useHover(sync);
  const bin = hover === null ? -1 : edges.findIndex((e, i) => hover >= e && hover < (edges[i + 1] ?? -Infinity));
  if (bin < 0) return <span className={cx(styles.entry, styles.total)}>{plural(total, "value")}</span>;
  return (
    <span className={styles.entry}>
      {formatNumber(edges[bin])} to {formatNumber(edges[bin + 1])}
      <span className={`num ${styles.reading}`}>
        {counts[bin]} ({formatNumber((100 * counts[bin]!) / total, 2)} %)
      </span>
    </span>
  );
}
