import { useMemo } from "react";
import { MetricsGrid, useChartSync } from "../../charts";
import { MetricsTable } from "../../state/metrics";
import { useMetrics } from "../../state/runs";
import { ChartIcon, EmptyState } from "../../ui";
import styles from "./aero.module.css";
import { latestCondition, withoutStart } from "./conditions";
import type { Flow } from "./flow";

/** Residuals and coefficients over the iterations of a finished solution. */
export function Convergence({ flow }: { flow: Flow }) {
  const table = useMemo(() => {
    const { step, ...measured } = flow.history;
    const names = Object.keys(measured);
    const length = Math.max(0, ...names.map((n) => measured[n]!.length));
    return new MetricsTable(Array.from({ length }, (_, i) => ({ iteration: step?.[i] ?? i, ...Object.fromEntries(names.map((n) => [n, measured[n]![i] ?? null])) })));
  }, [flow]);
  if (table.rows.length === 0) {
    return (
      <EmptyState icon={ChartIcon} title="Nothing to converge">
        This solver finds the solution in one step.
      </EmptyState>
    );
  }
  return <Curves id="solution" table={table} />;
}

/** The same for the condition that is being solved right now. */
export function LiveConvergence({ run }: { run: string }) {
  const { table } = useMetrics(run);
  const latest = useMemo(() => new MetricsTable(latestCondition(table.rows)), [table]);
  if (latest.rows.length === 0) {
    return (
      <EmptyState icon={ChartIcon} title="Waiting for the first numbers">
        Residuals and coefficients appear here while the solver iterates.
      </EmptyState>
    );
  }
  return <Curves id={run} table={latest} />;
}

function Curves({ id, table }: { id: string; table: MetricsTable }) {
  const sync = useChartSync();
  const runs = useMemo(() => [{ id, name: id, table: new MetricsTable(withoutStart(table.rows)) }], [id, table]);
  return (
    <div className={styles.convergence}>
      <MetricsGrid runs={runs} axis={table.axes[0] ?? "iteration"} sync={sync} height={210} />
      <p className={styles.remark}>Forces as the solver finds them, before estimated parts are added. The first fifth of the iterations, when the flow is only starting, is left out.</p>
    </div>
  );
}
