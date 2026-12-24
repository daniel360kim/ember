import { useMemo } from "react";
import type { AlgorithmSpec } from "../../../api/types";
import { LineChart, useChartSync, type Marker } from "../../../charts";
import { MAIN_COLOR } from "../../../domain/overlay";
import type { TrainingResult } from "../../../domain/training";
import type { Playback } from "../../../playback";
import type { MetricsTable } from "../../../state/metrics";
import { EmptyState, Segmented } from "../../../ui";
import { ALGORITHMS } from "../setup/algorithms";
import styles from "../train.module.css";
import { AXES, innerPlansFor, lastOf, ownSeries, plansFor, referenceLimits, sharedSeries, type Axis, type CurvePlan, type Drawn, type InnerPlan } from "./curves";

interface LearningProps {
  /** Whether everything is known that was measured until now. */
  loaded: boolean;
  run: Drawn;
  result: TrainingResult;
  algorithm: AlgorithmSpec["type"] | undefined;
  landing: boolean;
  /** Trainings laid over this one. */
  others: readonly Drawn[];
  axis: Axis;
  onAxis: (axis: Axis) => void;
  /** Marks the iteration whose flights are on screen, and moves there on a click. */
  cursor: Playback;
}

/** How the policy got better, next to the PID and the unguided rocket on the same flights. */
export function Learning({ loaded, run, result, algorithm, landing, others, axis: chosen, onAxis, cursor }: LearningProps) {
  const sync = useChartSync();
  const comparing = others.length > 0;
  // The iteration on screen has a place on this axis only.
  const axis = comparing ? chosen : "iteration";
  const plans = useMemo(() => plansFor(landing), [landing]);
  const inner = useMemo(() => (comparing ? [] : innerPlansFor(algorithm, run.table)), [comparing, algorithm, run.table]);
  const best = result.best?.iteration;
  const markers = useMemo((): Marker[] => (best === undefined || comparing ? [] : [{ x: best, label: "best" }]), [best, comparing]);
  const unnamed = useMemo(() => markers.map((m) => ({ ...m, label: "" })), [markers]);
  const drawn = useMemo(() => [{ ...run, color: MAIN_COLOR }, ...others], [run, others]);
  // Evaluations are rarer than iterations, so charts that show only them would end earlier than the others.
  const xRange = useMemo((): [number, number] => [0, Math.max(1, ...(comparing ? drawn : [run]).map(({ table }) => lastOf(table, axis)))], [comparing, drawn, run, axis]);
  if (run.table.rows.length === 0) return loaded ? <EmptyState title="No numbers yet">The curves begin with the first evaluation.</EmptyState> : <EmptyState title="Loading the curves" />;
  const shared = { sync, axis, xRange, ...(axis === "iteration" && !comparing && { cursor }) };
  return (
    <div className={styles.learning}>
      {comparing && (
        <div className={styles.axis}>
          <span className="section">Over</span>
          <Segmented label="Horizontal axis" size="sm" options={AXES} value={axis} onChange={onAxis} />
        </div>
      )}
      {plans.map((plan, i) => (
        <CurveChart key={plan.id} plan={plan} run={run} drawn={drawn} comparing={comparing} result={result} markers={i === 0 ? markers : unnamed} {...shared} />
      ))}
      {inner.length > 0 && (
        <section className={styles.inner}>
          <h3 className="section">Inside {ALGORITHMS[algorithm!].name}</h3>
          {inner.map((plan) => (
            <InnerChart key={plan.key} plan={plan} table={run.table} markers={unnamed} {...shared} />
          ))}
        </section>
      )}
    </div>
  );
}

const X_LABELS: Record<Axis, string> = { iteration: "Iteration", env_steps: "Control steps", wall_time: "Time (s)" };
const NONE: number[] = [];

interface ChartProps {
  markers: Marker[];
  sync: ReturnType<typeof useChartSync>;
  axis: Axis;
  xRange: [number, number];
  cursor?: Playback;
}

function CurveChart({ plan, run, drawn, comparing, result, markers, sync, axis, xRange, cursor }: ChartProps & { plan: CurvePlan; run: Drawn; drawn: readonly Drawn[]; comparing: boolean; result: TrainingResult }) {
  const series = useMemo(() => (comparing ? sharedSeries(drawn, plan, axis) : ownSeries(run.table, plan)), [comparing, drawn, plan, axis, run.table]);
  const limits = useMemo(() => referenceLimits(result, plan), [result.reference, plan]);
  return (
    <LineChart title={plan.title} height={comparing ? 210 : 186} x={NONE} xLabel={X_LABELS[axis]} series={series} limits={limits} markers={markers} xRange={xRange} yLog={plan.log} yRange={plan.range} sync={sync} playback={cursor} compactLegend={comparing} />
  );
}

function InnerChart({ plan, table, markers, sync, axis, xRange, cursor }: ChartProps & { plan: InnerPlan; table: MetricsTable }) {
  const series = useMemo(() => [{ id: plan.key, label: plan.title, ...table.points("iteration", plan.key), color: MAIN_COLOR }], [plan, table]);
  return (
    <div>
      <LineChart title={plan.title} height={140} x={NONE} xLabel={X_LABELS[axis]} series={series} markers={markers} xRange={xRange} yLog={plan.log} sync={sync} playback={cursor} />
      <p className={styles.note}>{plan.note}</p>
    </div>
  );
}
