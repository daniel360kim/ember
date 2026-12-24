import { useMemo } from "react";
import { AXIS_LABELS, LineChart, useChartSync, type Limit, type LineSeries } from "../../../charts";
import { SERIES } from "../../../lib/theme";
import type { MetricsTable } from "../../../state/metrics";
import styles from "../control.module.css";
import { fieldName } from "../design/names";
import type { TuneConfig } from "./tuning";

const NONE: number[] = [];
const PERCENT = { unit: "", display_unit: "%", display_scale: 100 };
const ROUND = AXIS_LABELS.iteration!.replace("Iteration", "Round");
const START: Limit[] = [{ y: 1, label: "start" }];

interface PathProps {
  table: MetricsTable;
  config: TuneConfig | null;
  /** Names the gains, which the table of results does otherwise. */
  named: boolean;
}

/** What the search has tried so far. Every round flies other rockets, so the results jump where the gains no longer do. */
export function Path({ table, config, named }: PathProps) {
  const sync = useChartSync();
  const gains = useMemo(() => {
    if (!config) return [];
    const { controller, bounds } = config;
    const names = Object.keys(bounds).length > 0 ? Object.keys(bounds) : table.measures.filter((m) => m in controller);
    return names.map((name, i): LineSeries => {
      const { x, y } = table.points("iteration", name);
      const start = Number((controller as unknown as Record<string, unknown>)[name]) || (y.at(-1) ?? 1);
      return { id: name, label: fieldName(controller.type, name, true), x: x.map((k) => k + 1), y: y.map((v) => v / start), color: SERIES[i] };
    });
  }, [table, config]);
  const line = (key: string): LineSeries[] => {
    const { x, y } = table.points("iteration", key);
    return x.length > 0 ? [{ id: key, label: key, x: x.map((k) => k + 1), y, ...(key !== "objective" && { unit: PERCENT }) }] : [];
  };
  const [score, held] = useMemo(() => [line("objective"), line(table.keys.includes("held_rate") ? "held_rate" : "success_rate")], [table]); // the name in older searches
  return (
    <>
      <div className={`${styles.gainsPath} ${styles.chart}`}>
        <LineChart title="Gains / start" height="fill" x={NONE} xLabel={ROUND} series={gains} yLog limits={START} sync={sync} compactLegend={!named} />
      </div>
      <div className={`${styles.scorePath} ${styles.chart}`}>
        <LineChart title={config?.method === "gradient" ? "Cost" : "Cost of the best"} height="fill" x={NONE} xLabel={ROUND} series={score} yLog sync={sync} />
      </div>
      <div className={`${styles.heldPath} ${styles.chart}`}>
        <LineChart title="Flights held" height="fill" x={NONE} xLabel={ROUND} series={held} sync={sync} />
      </div>
    </>
  );
}
