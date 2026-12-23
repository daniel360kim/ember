import { useMemo } from "react";
import type { RunInfo } from "../../api/types";
import { MetricsGrid, useChartSync } from "../../charts";
import { isActive } from "../../state/runs";
import type { MetricsTable } from "../../state/metrics";
import { ChartIcon, EmptyState } from "../../ui";
import { useMetricsOptions } from "./MetricsBar";
import styles from "./runs.module.css";

export function MetricsView({ run, table, loaded }: { run: RunInfo; table: MetricsTable; loaded: boolean }) {
  const sync = useChartSync();
  const { bar, axis, smoothing, keys } = useMetricsOptions([table]);
  const runs = useMemo(() => [{ id: run.id, name: run.name, table }], [run.id, run.name, table]);
  if (table.rows.length === 0) {
    if (!loaded) return <EmptyState title="Loading metrics" />;
    return (
      <EmptyState icon={ChartIcon} title={isActive(run) ? "Waiting for the first numbers" : "This run recorded no metrics"}>
        {isActive(run) ? "Charts appear as soon as the job reports something." : "Its log and files may still say what happened."}
      </EmptyState>
    );
  }
  return (
    <>
      {bar}
      <div className={styles.charts}>
        <MetricsGrid runs={runs} axis={axis} smoothing={smoothing} keys={keys} sync={sync} />
      </div>
    </>
  );
}
