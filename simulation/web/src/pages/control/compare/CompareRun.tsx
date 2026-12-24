import { useMemo } from "react";
import type { RunInfo } from "../../../api/types";
import { navigate } from "../../../app/router";
import { sentence } from "../../../lib/format";
import { isActive, useRun } from "../../../state/runs";
import { EmptyState, ErrorIcon, StatusDot } from "../../../ui";
import { conditionsOf } from "../conditions";
import styles from "../control.module.css";
import { JobHead } from "../jobs/JobHead";
import { TiltBands } from "../jobs/TiltBands";
import { usePage } from "../page";
import { useComparison, type CompareConfig, type Comparison } from "./comparison";
import { Differences } from "./Differences";
import { repeated } from "./entrants";
import { Failures } from "./Failures";
import { headline, ranked } from "./ranking";
import { RankingTable } from "./RankingTable";
import { Shares } from "./Shares";
import { usePicked } from "./usePicked";

/** A comparison: the ranking, how sure it is, how the tilts differ, and where each controller fails. */
export function CompareRun({ run }: { run: RunInfo }) {
  const { detail } = useRun(run.id);
  const { data, error, loading } = useComparison(run);
  const active = isActive(run);
  const repeat = () => {
    const config = detail?.config as unknown as CompareConfig | undefined;
    if (!config) return;
    usePage.setState({ comparing: repeated(config), conditions: conditionsOf(config) });
    navigate("control", [], { view: "compare" });
  };
  return (
    <div className={styles.jobRun}>
      <JobHead run={run} view="compare" onRepeat={repeat} />
      {data && data.flights > 0 && detail ? (
        <Results comparison={data} within={(detail.config as unknown as CompareConfig).max_tilt_deg} active={active} />
      ) : (
        <EmptyState icon={error ? ErrorIcon : undefined} title={run.status === "queued" ? "Waiting to take off" : active ? "The first flights are in the air" : loading ? "Loading the result" : "There is no result"}>
          {active ? "Results appear after the first hundred flights of every controller." : error ? sentence(error.message) : !loading && `The comparison ${run.status === "failed" ? "failed" : "was stopped"} before the first flights were over.`}
        </EmptyState>
      )}
    </div>
  );
}

function Results({ comparison, within, active }: { comparison: Comparison; within: number; active: boolean }) {
  const all = useMemo(() => ranked(comparison), [comparison]);
  const [picked, pick] = usePicked(all);
  const { sure, title, text } = headline(comparison);
  const bands = useMemo(() => all.map(({ contender, color }) => ({ contender, label: contender.name, color })), [all]);
  return (
    <>
      <div className={styles.outcome}>
        <div>
          <StatusDot tone={active ? "accent" : sure ? "ok" : "neutral"}>
            <strong>{title}</strong>
          </StatusDot>
          <p>
            {text} {active && "More flights are under way."}
          </p>
        </div>
      </div>
      <div className={styles.jobScroll}>
        <div className={`panes ${styles.comparison}`}>
          <div className={styles.ranking}>
            <RankingTable comparison={comparison} within={within} all={all} picked={picked!} onPick={pick} />
          </div>
          <div className={`${styles.tilts} ${styles.chart}`}>
            <TiltBands contenders={bands} bands={all.length < 3} />
          </div>
          <div className={`${styles.shares} ${styles.chart}`}>
            <Shares comparison={comparison} all={all} />
          </div>
          <Differences comparison={comparison} all={all} picked={picked!} />
          <Failures comparison={comparison} picked={picked!} />
        </div>
      </div>
    </>
  );
}
