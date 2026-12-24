import { useMemo } from "react";
import { api } from "../../../api/client";
import type { LogReading, Note, RunInfo } from "../../../api/types";
import { navigate } from "../../../app/router";
import { JobHead } from "../../../domain/JobHead";
import { OTHER_COLORS, useOverlay } from "../../../domain/overlay";
import { RunGate } from "../../../domain/RunGate";
import { sentence } from "../../../lib/format";
import { useParameters } from "../../../state/catalog";
import { useQuery } from "../../../state/query";
import { isActive, useMetrics, useRun, useRunsStore } from "../../../state/runs";
import { Badge, Button, EmptyState, ErrorIcon, Notice, Readout, ReadoutRow, Section, StatusDot } from "../../../ui";
import styles from "../calibrate.module.css";
import { estimatesOf, useCalibration, useOtherCalibration, type Calibration, type CalibrationConfig } from "../calibration";
import { repeatCalibration, useLogs } from "../data";
import { logId } from "../setup/setup";
import { kindOf, unknownLabel, withLabels } from "../unknowns";
import { clauseOf, differenceText, headline, listed } from "../words";
import { Estimates, type Compared } from "./Estimates";
import { figuresOf, followText, heightText } from "./figures";
import { OpenQuestions } from "./OpenQuestions";
import { ResultCharts } from "./ResultCharts";

/** A calibration by its id: how it goes, and what came out. */
export function RunView({ id }: { id: string }) {
  return (
    <RunGate id={id} kind="calibrate" noun="calibration" back={<Button onClick={() => navigate("calibrate")}>Back to the log</Button>}>
      {(run) => <CalibrationRun key={id} run={run} />}
    </RunGate>
  );
}

function CalibrationRun({ run }: { run: RunInfo }) {
  const { detail } = useRun(run.id);
  const { data: result, error, loading } = useCalibration(run);
  const config = useMemo(() => (detail?.config ?? null) as unknown as CalibrationConfig | null, [detail === null]);
  const active = isActive(run);
  const repeat = () => {
    if (config) repeatCalibration(config);
  };
  return (
    <div className={styles.run}>
      <JobHead run={run} onBack={() => navigate("calibrate")} onRepeat={repeat} />
      {result && config ? (
        <Result run={run} result={result} config={config} />
      ) : active ? (
        <UnderWay run={run} />
      ) : (
        <EmptyState icon={error ? ErrorIcon : undefined} title={loading ? "Loading the result" : "There is no result"}>
          {error ? sentence(error.message) : !loading && `The calibration ${run.status === "failed" ? "failed" : "was stopped"} before there was anything to show.`}
        </EmptyState>
      )}
    </div>
  );
}

/** What the fit has got to: the parameters after every round. */
function UnderWay({ run }: { run: RunInfo }) {
  const { table } = useMetrics(run.id);
  const { data: known } = useParameters();
  const last = table.rows.at(-1);
  const { detail } = useRun(run.id);
  const asked = (detail?.config as unknown as CalibrationConfig | undefined)?.parameters ?? [];
  const names = table.measures.filter((name) => asked.some((a) => name === a || name.startsWith(`${a}.`)));
  if (!last) return <EmptyState title="Getting ready">The first round takes longer than the others when the simulator has to be compiled for this rocket.</EmptyState>;
  return (
    <div className={styles.underWay}>
      <table>
        <thead>
          <tr>
            <th scope="col" className="section">So far</th>
            {table.rows.map((_, i) => (
              <th key={i} scope="col">{i + 1}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {names.map((name) => (
            <tr key={name}>
              <th scope="row">{unknownLabel(name)}</th>
              {table.column(name).map((value, i) => (
                <td key={i} className="num">{value !== null && known && differenceText(kindOf(name, known), value)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className={styles.hint}>Every round flies a handful of rockets that differ a little, and moves towards what the log shows. It ends when another round would change nothing.</p>
    </div>
  );
}

/** The log a calibration was made from, if it is still there: it knows what was put into a simulated flight. */
function useSource({ log, columns, scales, time_offset }: CalibrationConfig): LogReading | null {
  const { data: logs } = useLogs();
  const there = logs?.some((l) => l.id === logId(log)) ?? false;
  return useQuery(there ? `log-of:${log}` : null, () => api.logs.read(logId(log), { columns, scales, time_offset })).data;
}

/** Calibrations picked for comparison, as far as they are loaded. Hooks have to be called equally often, hence one call per slot. */
function useCompared(main: string): Compared[] {
  const { slots } = useOverlay();
  const runs = useRunsStore((s) => s.runs);
  const results = [useOtherCalibration(slots[0] || null), useOtherCalibration(slots[1] || null), useOtherCalibration(slots[2] || null), useOtherCalibration(slots[3] || null), useOtherCalibration(slots[4] || null)].map(({ data }) => data);
  return results.flatMap((result, i) => (result && slots[i] !== main ? [{ id: slots[i]!, name: runs.find((r) => r.id === slots[i])?.name ?? "another", color: OTHER_COLORS[i]!, result }] : []));
}

function Result({ run, result, config }: { run: RunInfo; result: Calibration; config: CalibrationConfig }) {
  const source = useSource(config);
  const others = useCompared(run.id);
  const { tone, title, others: more } = headline(result);
  const also = more.length > 0 ? `${sentence(listed(more.slice(0, 3).map(clauseOf)))}.` : "";
  const figures = figuresOf(result);
  const simulated = source?.simulated ?? null;
  return (
    <>
      <div className={styles.outcome}>
        <StatusDot tone={tone}>
          <strong>{title}</strong>
          {simulated && <Badge>simulated flight</Badge>}
        </StatusDot>
        <p>
          {also} {followText(result)} {heightText(result)}
        </p>
      </div>
      <div className={styles.figures}>
        <ReadoutRow>
          {figures.map(({ id, label, value, unit, beside, hint }) => (
            <Readout key={id} label={label} value={value} unit={unit} delta={beside} hint={hint} />
          ))}
        </ReadoutRow>
      </div>
      <div className={styles.resultScroll}>
        <div className={`panes ${styles.result}`}>
          <div className={styles.found}>
            <Estimates title="Rocket and day" estimates={estimatesOf(result)} simulated={simulated} others={others} explained />
            <Notes notes={result.notes} />
            <OpenQuestions result={result} config={config} />
            {result.instruments.length > 0 && (
              <Section title="Instruments" meta="fitted along the way" defaultOpen={false} className={styles.instruments}>
                <p className={styles.hint}>Barometers trail behind and take the air for warmer or colder than it is. Left out, such errors would be blamed on the rocket.</p>
                <Estimates title="Error" estimates={result.instruments} />
              </Section>
            )}
          </div>
          <ResultCharts run={run.id} result={result} />
        </div>
      </div>
    </>
  );
}

/** Keys of remarks that stand next to the parameter they are about, or in the headline. */
const SAID_ELSEWHERE = new Set(["unusual", "unfinished"]);
/** Those that need more words for people who do not fit curves for a living. */
const PLAINER: Record<string, string> = {
  crooked: "Take the uncertainties as rough estimates. Within them the simulated flight does not change in step with these parameters, and they are computed as if it did",
};
/** Those that ask for something to be done. */
const PRESSING = new Set(["contradiction", "limit", "opposite", "position", "rest"]);

function Notes({ notes }: { notes: readonly Note[] }) {
  const shown = notes.filter(({ key }) => !SAID_ELSEWHERE.has(key));
  if (shown.length === 0) return null;
  return (
    <Notice tone={shown.some(({ key }) => PRESSING.has(key)) ? "warn" : "neutral"}>
      {shown.map(({ key, text }) => (
        <p key={text}>{PLAINER[key] ?? sentence(withLabels(text))}.</p>
      ))}
    </Notice>
  );
}
