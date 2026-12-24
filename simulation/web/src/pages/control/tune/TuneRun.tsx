import { useMemo, type ReactNode } from "react";
import type { RunInfo } from "../../../api/types";
import { navigate } from "../../../app/router";
import { SERIES, theme } from "../../../lib/theme";
import { isActive, useMetrics, useRun } from "../../../state/runs";
import { Button, EmptyState, Notice, StatusDot } from "../../../ui";
import { useComparison, type Comparison } from "../compare/comparison";
import { against, type Against } from "../compare/ranking";
import { conditionsOf } from "../conditions";
import styles from "../control.module.css";
import { designText } from "../design/kinds";
import { fieldName } from "../design/names";
import { JobHead } from "../jobs/JobHead";
import { TiltBands } from "../jobs/TiltBands";
import { useStart } from "../jobs/useStart";
import { startFrom, usePage } from "../page";
import { Found } from "./Found";
import { Path } from "./Path";
import { atTheEdge, NEW, OLD, outcomeText, tuneSummary, type TuneConfig, type TuneSummary } from "./tuning";

/** A search of gains: how it goes, and what came out. */
export function TuneRun({ run }: { run: RunInfo }) {
  const { detail } = useRun(run.id);
  const config = useMemo(() => (detail?.config ?? null) as unknown as TuneConfig | null, [detail === null]);
  const { table } = useMetrics(run.id);
  const summary = tuneSummary(run.summary);
  const test = useComparison(run);
  const versus = (test.data && against(test.data.pairs, NEW)[0]) ?? null;
  const active = isActive(run);
  const repeat = () => {
    if (!config) return;
    const { bounds, method, robustness, flights, iterations, controller, estimator } = config;
    startFrom({ preset: null, name: run.name, design: { controller, estimator } });
    usePage.setState({
      tuning: { bounds: Object.fromEntries(Object.entries(bounds).map(([name, [low, high]]) => [name, { on: true, low, high }])), method, robustness, flights, iterations, name: "" },
      conditions: conditionsOf(config),
    });
    navigate("control", [], { view: "tune" });
  };
  return (
    <div className={styles.jobRun}>
      <JobHead run={run} view="tune" onRepeat={repeat} />
      {summary && !test.loading && <Outcome summary={summary} versus={versus}>{config && !versus && <Test config={config} summary={summary} />}</Outcome>}
      <div className={styles.jobScroll}>
        {summary || table.rows.length > 0 ? (
          <div className={`panes ${styles.path}`} data-done={summary ? (versus ? "tested" : "untested") : undefined}>
            {summary && (
              <>
                <Found summary={summary} versus={versus} />
                {versus && <FinalTest comparison={test.data!} />}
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

/** Flies the gains of a search that was stopped too early for that against those it started from. */
function Test({ config, summary }: { config: TuneConfig; summary: TuneSummary }) {
  const { busy, start } = useStart("evaluate");
  const { name, vehicle, environment, launch, estimator, guidance, dispersions, controller } = config;
  const contenders = [{ name: `Before, ${designText(controller)}`, controller }, { name: `After, ${designText(summary.controller)}`, controller: summary.controller }];
  return (
    <Button busy={busy} onClick={() => void start({ name: `Test of ${name}`, vehicle, environment, launch, estimator, guidance, dispersions, contenders })}>
      Test them now
    </Button>
  );
}

/** What the search came to, in words. */
function Outcome({ summary, versus, children }: { summary: TuneSummary; versus: Against | null; children: ReactNode }) {
  const { tone, title, text } = outcomeText(summary, versus);
  const edge = atTheEdge(summary.gains);
  return (
    <div className={styles.outcome}>
      <div>
        <StatusDot tone={tone}>
          <strong>{title}</strong>
        </StatusDot>
        <p>{text}</p>
      </div>
      {children}
      {edge.length > 0 && (
        <Notice tone="warn">
          {edge.map((name) => fieldName(summary.controller.type, name, true)).join(" and ")} ended at the edge of the range. More room there may give a better result.
        </Notice>
      )}
    </div>
  );
}

const LABELS: Record<string, string> = { [OLD]: "Before", [NEW]: "After" };

/** Tilts of the old and of the new gains in the flights that decide. */
function FinalTest({ comparison }: { comparison: Comparison }) {
  const contenders = useMemo(
    () => comparison.contenders.map((contender) => ({ contender, label: LABELS[contender.name] ?? contender.name, color: contender.name === NEW ? SERIES[0] : theme.textDim })),
    [comparison],
  );
  return (
    <div className={`${styles.test} ${styles.chart}`}>
      <TiltBands contenders={contenders} bands />
    </div>
  );
}
