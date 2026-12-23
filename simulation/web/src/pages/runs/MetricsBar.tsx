import { useState } from "react";
import { AXIS_LABELS } from "../../charts";
import { humanize } from "../../lib/format";
import type { MetricsTable } from "../../state/metrics";
import { SearchField, Segmented, Slider } from "../../ui";
import styles from "./runs.module.css";

/** How the metrics charts are drawn: x axis, smoothing, and which metrics. */
export function useMetricsOptions(tables: MetricsTable[]) {
  const [axis, setAxis] = useState("iteration");
  const [smoothing, setSmoothing] = useState(0);
  const [filter, setFilter] = useState("");
  const axes = [...new Set(tables.flatMap((t) => t.axes))];
  const measures = [...new Set(tables.flatMap((t) => t.measures))];
  const keys = measures.filter((key) => humanize(key).toLowerCase().includes(filter.toLowerCase()) || key.includes(filter.toLowerCase()));
  const bar = (
    <div className={styles.metricsBar}>
      {axes.length > 1 && (
        <Segmented size="sm" label="Horizontal axis" options={axes.map((a) => ({ value: a, label: AXIS_LABELS[a]?.replace(/ \(.*/, "") ?? humanize(a) }))} value={axes.includes(axis) ? axis : axes[0]!} onChange={setAxis} />
      )}
      <label>
        Smoothing
        <span className={styles.smoothing}>
          <Slider label="Smoothing" min={0} max={0.98} step={0.02} value={smoothing} valueText={smoothing.toFixed(2)} onChange={setSmoothing} />
        </span>
        <span className="num">{smoothing.toFixed(2)}</span>
      </label>
      {measures.length > 6 && <SearchField size="sm" className={styles.metricsFilter} value={filter} onChange={setFilter} placeholder="Filter metrics" aria-label="Filter metrics" />}
    </div>
  );
  return { bar, axis: axes.includes(axis) ? axis : (axes[0] ?? "iteration"), smoothing, keys };
}
