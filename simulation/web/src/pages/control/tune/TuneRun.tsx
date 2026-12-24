import { useMemo, type CSSProperties } from "react";
import type { TuneSpec, VehicleSpec } from "../../../api/specs";
import type { RunInfo } from "../../../api/types";
import { navigate } from "../../../app/router";
import { AXIS_LABELS, LineChart, useChartSync, type LineSeries } from "../../../charts";
import { formatNumber, formatQuantity } from "../../../lib/format";
import { SERIES, theme } from "../../../lib/theme";
import type { MetricsTable } from "../../../state/metrics";
import { isActive, useMetrics, useRun } from "../../../state/runs";
import { useVehicle } from "../../../state/vehicle";
import { Button, CheckIcon, EmptyState, Notice, StatusDot, tip, toast, useCommands } from "../../../ui";
import { useComparison } from "../compare/comparison";
import styles from "../control.module.css";
import { fieldName } from "../design/names";
import { JobHead } from "../jobs/JobHead";
import { TiltBands } from "../jobs/TiltBands";
import { startFrom, usePage } from "../page";
import { atTheEdge, comparisonRows, outcomeText, tuneSummary, type Row, type TuneSummary } from "./tuning";

type Config = TuneSpec & { vehicle: VehicleSpec };

/** A search of gains: how it goes, and what came out. */
export function TuneRun({ run }: { run: RunInfo }) {
  const { detail } = useRun(run.id);
  const config = useMemo(() => (detail?.config ?? null) as unknown as Config | null, [detail === null]);
  const { table } = useMetrics(run.id);
  const summary = tuneSummary(run.summary);
  const active = isActive(run);
  const repeat = () => {
    if (!config) return;
    const { bounds, method, robustness, flights, iterations, controller, estimator, dispersions, environment } = config;
    startFrom({ preset: null, name: run.name, design: { controller, estimator } });
    usePage.setState({
      tuning: { bounds: Object.fromEntries(Object.entries(bounds).map(([name, [low, high]]) => [name, { on: true, low, high }])), method, robustness, flights, iterations, name: "" },
      conditions: { wind: environment.wind.model === "none" ? 0 : environment.wind.speed, turbulence: environment.turbulence.intensity, dispersions },
    });
    navigate("control", [], { view: "tune" });
  };
  return (
    <div className={styles.jobRun}>
      <JobHead run={run} view="tune" onRepeat={repeat} />
      {summary && <Outcome summary={summary} />}
      <div className={styles.jobScroll}>
        {summary || table.rows.length > 0 ? (
          <div className={`panes ${styles.path}`} data-done={summary !== null || undefined}>
            {summary && (
              <>
                <Found summary={summary} />
                <FinalTest run={run} />
              </>
            )}
            <Path table={table} config={config} named={summary === null} />
          </div>
        ) : (
          <EmptyState title={active ? "Getting ready" : "The search ended before its first round"}>{active && "The first round takes longer than the others, because the simulator is compiled for this rocket."}</EmptyState>
        )}
      </div>
    </div>
  );
}

function Outcome({ summary }: { summary: TuneSummary }) {
  const { better, text } = outcomeText(summary);
  const edge = atTheEdge(summary.gains);
  return (
    <div className={styles.outcome}>
      <StatusDot tone={better ? "ok" : "neutral"}>
        <strong>{better ? "Better gains found" : "The old gains stay"}</strong>
      </StatusDot>
      <p>{text}</p>
      {edge.length > 0 && (
        <Notice tone="warn">
          {edge.map((name) => fieldName(summary.controller.type, name, true)).join(" and ")} ended at the edge of the range. More room there may give a better result.
        </Notice>
      )}
    </div>
  );
}

/** The gains and what they do, before and after. */
function Found({ summary }: { summary: TuneSummary }) {
  const { flown, margins } = comparisonRows(summary);
  return (
    <div className={styles.found}>
      <table>
        <thead>
          <tr>
            <th scope="col" className="section">Gains</th>
            <th scope="col">Before</th>
            <th scope="col">After</th>
            <th scope="col" className={styles.searched}>In the range searched</th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(summary.gains).map(([name, g], i) => {
            const place = (v: number) => (g.low > 0 ? Math.log(v / g.low) / Math.log(g.high / g.low) : (v - g.low) / (g.high - g.low));
            return (
              <tr key={name}>
                <th scope="row">
                  <span className={styles.dot} style={{ background: SERIES[i] }} /> {fieldName(summary.controller.type, name)}
                </th>
                <td className="num">{formatNumber(g.before, 3)}</td>
                <td className="num">{formatNumber(g.after, 3)}</td>
                <td className={styles.searched} {...tip(`${formatNumber(g.low, 2)} to ${formatNumber(g.high, 2)}`)}>
                  <span className={styles.track}>
                    {[g.before, g.after].map((value, i) => (
                      <span key={i} style={{ "--at": place(value) } as CSSProperties} />
                    ))}
                  </span>
                </td>
              </tr>
            );
          })}
        </tbody>
        {flown.length > 0 && <Rows title="In 200 new flights" rows={flown} />}
        <Rows title="Margins of the nominal rocket" rows={margins} />
      </table>
    </div>
  );
}

function Rows({ title, rows }: { title: string; rows: readonly Row[] }) {
  return (
    <tbody>
      <tr>
        <th colSpan={4} className="section">
          {title}
        </th>
      </tr>
      {rows.map(({ id, label, hint, unit, before, after, better }) => {
        const change = before === null || after === null ? 0 : (after - before) * better;
        const small = before !== null && after !== null && Math.abs(after - before) < 0.02 * Math.abs(before);
        return (
          <tr key={id}>
            <th scope="row" {...tip(hint)}>{label}</th>
            <td className="num">{formatQuantity(before, unit, 3)}</td>
            <td className="num">{formatQuantity(after, unit, 3)}</td>
            <td className={styles.searched}>{change === 0 || small ? "" : <StatusDot tone={change > 0 ? "ok" : "warn"}>{change > 0 ? "better" : "worse"}</StatusDot>}</td>
          </tr>
        );
      })}
    </tbody>
  );
}

const LABELS: Record<string, string> = { before: "Before", after: "After" };

function FinalTest({ run }: { run: RunInfo }) {
  const { data } = useComparison(run);
  const contenders = useMemo(() => (data?.contenders ?? []).map((contender) => ({ contender, label: LABELS[contender.name] ?? contender.name, color: contender.name === "after" ? SERIES[0] : theme.textDim })), [data]);
  return (
    <div className={`${styles.test} ${styles.chart}`}>
      <TiltBands contenders={contenders} bands />
    </div>
  );
}

const PERCENT = { unit: "", display_unit: "%", display_scale: 100 };

interface PathProps {
  table: MetricsTable;
  config: Config | null;
  /** Names the gains, which the table of results does otherwise. */
  named: boolean;
}

/** What the search has tried so far. Every round flies other rockets, so the results jump where the gains no longer do. */
function Path({ table, config, named }: PathProps) {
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
    return x.length > 0 ? [{ id: key, label: key, x: x.map((k) => k + 1), y, ...(key === "success_rate" && { unit: PERCENT }) }] : [];
  };
  const [score, held] = useMemo(() => [line("objective"), line("success_rate")], [table]);
  return (
    <>
      <div className={`${styles.gainsPath} ${styles.chart}`}>
        <LineChart title="Gains / start" height="fill" x={NONE} xLabel={ROUND} series={gains} yLog limits={START} sync={sync} compactLegend={!named} />
      </div>
      <div className={`${styles.scorePath} ${styles.chart}`}>
        <LineChart title="Cost of the best" height="fill" x={NONE} xLabel={ROUND} series={score} yLog sync={sync} />
      </div>
      <div className={`${styles.heldPath} ${styles.chart}`}>
        <LineChart title="Flights held" height="fill" x={NONE} xLabel={ROUND} series={held} sync={sync} />
      </div>
    </>
  );
}

const NONE: number[] = [];
const ROUND = AXIS_LABELS.iteration!.replace("Iteration", "Round");
const START = [{ y: 1, label: "start" }];

/** Puts the result of a search into the form. */
export function TakeOver({ run }: { run: RunInfo }) {
  const { detail } = useRun(run.id);
  const open = useVehicle((s) => s.draft?.name);
  const config = detail?.config as unknown as Config | undefined;
  const summary = tuneSummary(run.summary);
  const other = config && config.vehicle.name !== open ? `The search was about ${config.vehicle.name}` : null;
  const reason = !summary || !config ? "There is no result yet" : other;
  const take = () => {
    const undo = startFrom({ preset: null, name: run.name, design: { controller: summary!.controller, estimator: config!.estimator } });
    navigate("control");
    toast.success("The new gains are in the form", { action: { label: "Undo", run: undo } });
  };
  useCommands([{ id: "control.take", section: "Control", title: "Take over the gains that were found", icon: CheckIcon, disabled: reason !== null, run: take }]);
  return (
    <span {...tip(reason ?? undefined)}>
      <Button variant="primary" icon={CheckIcon} disabled={reason !== null} onClick={take}>
        Take over these gains
      </Button>
    </span>
  );
}
