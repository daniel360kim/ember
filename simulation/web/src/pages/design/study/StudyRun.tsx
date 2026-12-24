import { useMemo } from "react";
import type { RunInfo } from "../../../api/types";
import { navigate } from "../../../app/router";
import { JobHead } from "../../../domain/JobHead";
import { RunGate } from "../../../domain/RunGate";
import { sentence } from "../../../lib/format";
import { useSchemas } from "../../../state/catalog";
import { isActive, useRun } from "../../../state/runs";
import { Button, EmptyState, ErrorIcon, Notice, StatusDot } from "../../../ui";
import { Comparison } from "./Comparison";
import { DesignChart } from "./DesignChart";
import { changeStudy, pick, settingsFrom, usePicked } from "./settings";
import { Shapes, useShape } from "./Shapes";
import { outcomeOf, remarksOf, sticksOut, useStudy, vehicleOf, type Study, type StudyConfig } from "./study";
import styles from "./study.module.css";

const toSetup = () => navigate("design", [], { view: "study" });

/** A design study by its id: how the search goes, and what every design scored. */
export function StudyRun({ id }: { id: string }) {
  return (
    <RunGate id={id} kind="optimize" noun="design study" back={<Button onClick={toSetup}>Back to the setup</Button>}>
      {(run) => <StudyView key={id} run={run} />}
    </RunGate>
  );
}

function StudyView({ run }: { run: RunInfo }) {
  const { detail } = useRun(run.id);
  const { data: schemas } = useSchemas();
  const { data: study, error, loading } = useStudy(run);
  const config = useMemo(() => (detail?.config ?? null) as unknown as StudyConfig | null, [detail === null]);
  const active = isActive(run);
  const repeat = () => {
    if (!config || !schemas) return;
    changeStudy(settingsFrom(config, schemas.vehicle));
    toSetup();
  };
  return (
    <div className={styles.run}>
      <JobHead run={run} onBack={toSetup} onRepeat={repeat} />
      {study && config ? (
        <Result run={run} study={study} config={config} active={active} />
      ) : active ? (
        <EmptyState title="Getting ready">The first round takes longer than the others when the simulator has to be compiled for this rocket.</EmptyState>
      ) : (
        <EmptyState icon={error ? ErrorIcon : undefined} title={loading ? "Loading the result" : "There is no result"}>
          {error ? sentence(error.message) : !loading && `The study ${run.status === "failed" ? "failed" : "was stopped"} before its first round was done.`}
        </EmptyState>
      )}
    </div>
  );
}

function Result({ run, study, config, active }: { run: RunInfo; study: Study; config: StudyConfig; active: boolean }) {
  const { tone, title, text } = outcomeOf(study, active);
  const number = usePicked(run.id) ?? study.best;
  const show = (next: number) => pick(run.id, next === study.best ? null : next);
  const vehicle = useMemo(() => vehicleOf(config, study, number), [config, number, study.designs[number]!.values.join()]);
  const [before, after] = [useShape(config.vehicle, `${run.id}:before`), useShape(vehicle, `${run.id}:after`)];
  const loose = before?.analysis && after?.analysis ? sticksOut(before.analysis, after.analysis) : null;
  const remarks = active ? null : remarksOf(study);
  return (
    <>
      <div className={styles.outcome}>
        <StatusDot tone={tone}>
          <strong>{title}</strong>
        </StatusDot>
        <p>{text}</p>
        {(loose || remarks) && (
          <div className={styles.remarks}>
            <Notice tone={loose || remarks?.pressing ? "warn" : "neutral"}>
              {loose} {remarks?.text}
            </Notice>
          </div>
        )}
      </div>
      <div className={styles.resultScroll}>
        <div className={`panes ${styles.result}`}>
          <DesignChart study={study} active={active} picked={number} onPick={show} />
          <div className={styles.compared}>
            <Comparison study={study} number={number} onBest={() => show(study.best)} />
            <p className={styles.pickHint}>Click a design in the chart to see it here instead of the best one, or go to it with the arrow keys and press Enter.</p>
          </div>
          <Shapes before={before} after={after} title={number === study.best ? "Best design" : `Design ${number}`} />
        </div>
      </div>
    </>
  );
}
