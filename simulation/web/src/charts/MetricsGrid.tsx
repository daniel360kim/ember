import { useMemo } from "react";
import { figureOf } from "../domain/figures";
import { humanize } from "../lib/format";
import { SERIES, withAlpha } from "../lib/theme";
import type { MetricsTable } from "../state/metrics";
import styles from "./charts.module.css";
import type { LineSeries } from "./data";
import { LineChart } from "./LineChart";
import { smooth } from "./smooth";
import type { ChartSync } from "./sync";

/** The metrics of one run. */
export interface MetricsSource {
  id: string;
  name: string;
  table: MetricsTable;
  /** Fixed for as long as the run is on screen. */
  color?: string;
}

interface MetricsGridProps {
  runs: MetricsSource[];
  /** Column on the x axis: "iteration", "wall_time" or "env_steps". */
  axis: string;
  /** Weight of the moving average, 0 to 0.99. The raw curve stays visible behind it. */
  smoothing?: number;
  /** Which metrics, in this order; all by default. */
  keys?: string[];
  sync: ChartSync;
  height?: number;
}

export const AXIS_LABELS: Record<string, string> = { iteration: "Iteration", wall_time: "Wall time (s)", env_steps: "Environment steps", step: "Step" };

/** Metrics that span orders of magnitude are read on a logarithmic axis. */
const LOGARITHMIC = /loss|residual|learning_rate|grad_norm|sigma/;

/** One chart per metric, with a line per run. With several runs, show their names and colours next to it. */
export function MetricsGrid({ runs, axis, smoothing = 0, keys, sync, height = 200 }: MetricsGridProps) {
  const shown = keys ?? [...new Set(runs.flatMap((r) => r.table.measures))];
  return (
    <div className={styles.grid}>
      {shown.map((key) => (
        <MetricChart key={key} metric={key} runs={runs} axis={axis} smoothing={smoothing} sync={sync} height={height} />
      ))}
    </div>
  );
}

function MetricChart({ metric, runs, axis, smoothing, sync, height }: Required<Omit<MetricsGridProps, "keys">> & { metric: string }) {
  const { label, meta: unit } = figureOf(metric);
  const series = useMemo(
    () =>
      runs.flatMap((run, i): LineSeries[] => {
        const { x, y } = run.table.points(axis, metric);
        if (x.length === 0) return [];
        const color = run.color ?? SERIES[i % SERIES.length]!;
        const line = { x, unit, label: runs.length > 1 ? run.name : label };
        if (smoothing <= 0) return [{ ...line, id: run.id, y, color }];
        return [
          { ...line, id: `${run.id}/raw`, label: `${line.label}, raw`, y, color: withAlpha(color, 0.3), behind: run.id },
          { ...line, id: run.id, y: smooth(y, smoothing), color },
        ];
      }),
    [runs, axis, metric, smoothing, unit, label],
  );
  const positive = LOGARITHMIC.test(metric) && series.every((s) => Array.from(s.y as number[]).every((v) => v > 0));
  return (
    <LineChart
      title={label}
      x={NONE}
      xLabel={AXIS_LABELS[axis] ?? humanize(axis)}
      series={series}
      sync={sync}
      height={height}
      yLog={positive}
      compactLegend={runs.length > 2}
    />
  );
}

const NONE: number[] = [];
