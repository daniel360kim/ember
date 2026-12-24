import { useMemo, type ReactNode } from "react";
import { MetricsGrid, useChartSync, type MetricsSource } from "../../charts";
import { MEDIAN, resultsOf } from "../../domain/figures";
import { RunStatusLabel } from "../../domain/run";
import { slotColors, type Slots } from "../../domain/slots";
import type { RunInfo } from "../../api/types";
import { differences } from "../../lib/diff";
import { NO_VALUE } from "../../lib/format";
import { useMetrics, useRun } from "../../state/runs";
import { EmptyState, Section, tip } from "../../ui";
import { useMetricsOptions } from "./MetricsBar";
import styles from "./runs.module.css";

interface Compared extends MetricsSource {
  info: RunInfo;
  config: Record<string, unknown> | null;
}

/** The run in one slot; empty slots load nothing. */
function useSlot(slots: Slots, index: number): Compared[] {
  const id = slots[index] || null;
  const { info, detail } = useRun(id);
  const { table } = useMetrics(id);
  return info ? [{ id: info.id, name: info.name, color: slotColors(slots).get(info.id), info, config: detail?.config ?? null, table }] : [];
}

/** Hooks have to be called equally often on every render, hence one call per possible slot. */
function useCompared(slots: Slots): Compared[] {
  return [useSlot(slots, 0), useSlot(slots, 1), useSlot(slots, 2), useSlot(slots, 3), useSlot(slots, 4), useSlot(slots, 5)].flat();
}

/** Several runs side by side: headline figures, differing settings, and their metrics in common charts. */
export function CompareView({ slots }: { slots: Slots }) {
  const runs = useCompared(slots);
  const sync = useChartSync();
  const { bar, axis, smoothing, keys } = useMetricsOptions(runs.map((r) => r.table));
  const complete = runs.every((r) => r.config);
  // The settings of a run never change, so ids stand for them.
  const changes = useMemo(() => (complete ? differences(runs.map((r) => r.config), ["name"]) : []), [complete, runs.map((r) => r.id).join()]);
  const results = runs.map((r) => new Map(resultsOf(r.info.summary).map((result) => [result.key, result])));
  const names = new Map(results.flatMap((of) => [...of.values()].map(({ key, label }) => [key, label] as const)));
  return (
    <div className={styles.body}>
      <Section title="Results" className={styles.compareSection}>
        <Matrix
          runs={runs}
          rows={[
            { name: "Status", cells: runs.map((r) => <RunStatusLabel key={r.id} run={r.info} />) },
            ...[...names].map(([key, name]) => ({
              name,
              cells: results.map((of) => {
                const { text = NO_VALUE, range } = of.get(key) ?? {};
                return range ? <span {...tip(MEDIAN)}>{text} <small className="dim">median, {range}</small></span> : text;
              }),
            })),
          ]}
        />
      </Section>
      <Section title="Different settings" meta={String(changes.length)} className={styles.compareSection} defaultOpen={changes.length <= 12}>
        {changes.length > 0 ? (
          <Matrix runs={runs} rows={changes.map(({ path, values }) => ({ name: path, cells: values.map(settingText) }))} />
        ) : (
          <p className="dim">{complete ? "These runs have the same settings." : "Loading"}</p>
        )}
      </Section>
      {keys.length > 0 ? (
        <>
          {bar}
          <div className={styles.charts}>
            <MetricsGrid runs={runs} axis={axis} smoothing={smoothing} keys={keys} sync={sync} />
          </div>
        </>
      ) : (
        <EmptyState title="These runs recorded no metrics" />
      )}
    </div>
  );
}

const settingText = (value: unknown): string => (value === undefined ? NO_VALUE : typeof value === "string" ? value : JSON.stringify(value));

interface MatrixProps {
  runs: Compared[];
  rows: { name: string; cells: ReactNode[] }[];
}

/** One column per run, headed by its name and colour. */
function Matrix({ runs, rows }: MatrixProps) {
  return (
    <div className={styles.matrixScroll}>
      <table className={styles.matrix}>
        <thead>
          <tr>
            <th />
            {runs.map((run) => (
              <th key={run.id} scope="col">
                <span className={styles.swatch} style={{ background: run.color }} /> {run.name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.name}>
              <th scope="row">{row.name}</th>
              {row.cells.map((cell, i) => (
                <td key={runs[i]!.id} className="num">
                  {cell}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
