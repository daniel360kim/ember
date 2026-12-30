import type { LoopAnalysis } from "../../../api/types";
import { isPolar } from "../../../domain/controllers";
import { factorOf, instantAt, isWeak, MARGIN_LIST, marginAt, shortfall, toneOf } from "../../../domain/margins";
import { moment, verdictOf } from "../../../domain/stability";
import { formatNumber, sentence } from "../../../lib/format";
import { displayUnit, unitLabel } from "../../../lib/units";
import { useCursor } from "../../../playback";
import { useVehicle } from "../../../state/vehicle";
import { Button, EmptyState, ErrorIcon, Notice, Readout, ReadoutRow, StatusDot } from "../../../ui";
import { canSteer, useLoops, type AnalysedLoop, type Drawn } from "../data";
import { NoSteering } from "../NoSteering";
import styles from "../control.module.css";
import { setDesign, usePage, type Setup } from "../page";
import { BodeChart, PoleChart, StepChart } from "./LoopCharts";
import { MarginCharts } from "./MarginCharts";
import { PhaseTable } from "./PhaseTable";

/** Whether the loop is stable through the burn, by how much, and why it is not more. */
export function StabilityView({ setup, drawn }: { setup: Setup; drawn: readonly Drawn[] }) {
  const time = usePage((s) => s.time);
  const vehicle = useVehicle((s) => s.draft);
  const { present: { data, error, stale }, loops } = useLoops(drawn, time);
  if (!canSteer(setup.design)) return <NoSteering design={setup.design} />;
  if (!data) {
    return (
      <EmptyState icon={error ? ErrorIcon : undefined} title={error ? "The loop could not be analysed" : "Working out the stability"}>
        {error ? sentence(error.message) : "The first time takes a few seconds."}
      </EmptyState>
    );
  }
  return (
    <div className={styles.stability}>
      {error && !stale && <Notice tone="danger">{sentence(error.message)}</Notice>}
      {vehicle && isPolar(vehicle) && (
        <Notice tone="warn">These margins are those of an X/Y gimbal with the tilt servo of this polar mount. They leave out the time that the mount takes to turn, which can lose a rocket that looks stable here. Judge it by the Compare tab, which flies it in wind.</Notice>
      )}
      <VerdictBar analysis={data} setup={setup} />
      <Margins analysis={data} stale={stale} />
      <Charts loops={loops} />
    </div>
  );
}

function VerdictBar({ analysis, setup }: { analysis: LoopAnalysis; setup: Setup }) {
  const { controller } = setup.design;
  const { tone, title, text, caveat, remedy } = verdictOf(analysis, controller);
  return (
    <div className={styles.verdict}>
      <div>
        <StatusDot tone={tone}>
          <strong>{title}</strong>
        </StatusDot>
        <p>
          {text} {caveat}
        </p>
      </div>
      {remedy && <Button onClick={() => setDesign(setup, { ...setup.design, controller: remedy.apply(controller) })}>{remedy.label}</Button>}
    </div>
  );
}

/** The margins at the instant looked at. */
function Margins({ analysis, stale }: { analysis: LoopAnalysis; stale: boolean }) {
  const { sweep, burn, time, worst } = analysis;
  const chosen = usePage((s) => s.time);
  const i = instantAt(sweep.time, time);
  return (
    <div className={styles.margins}>
      <div className={styles.instant}>
        <Readout label={time === worst ? "Worst moment" : "Moment"} value={formatNumber(time, 3)} unit="s" stale={stale} hint="Seconds after ignition. The numbers beside it and the charts on the right are about this moment. A click in one of the charts over time shows another." />
        {chosen !== null && time !== worst ? (
          <Button size="sm" variant="quiet" onClick={() => usePage.setState({ time: null })}>
            Show the worst
          </Button>
        ) : (
          <p>{moment(time, burn).replace(/^at [\d.]+ s$/, "Click a chart for another")}</p>
        )}
      </div>
      <ReadoutRow className={styles.marginRow}>
        {MARGIN_LIST.map((m) => {
          const value = shortfall(analysis, m, i) ?? marginAt(sweep, m, i);
          const { unit, scale } = displayUnit(m.unit);
          const factor = m.id === "up" ? factorOf(value) : m.id === "down" ? factorOf(-value) : null;
          return (
            <Readout
              key={m.id} label={m.label} hint={m.hint} stale={stale} value={value === Infinity ? "any" : formatNumber(value * scale, 2).replace("-", "−")}
              unit={Number.isFinite(value) ? unitLabel(unit) : ""} status={Number.isNaN(value) ? undefined : toneOf(m, value)} delta={factor !== null && Number.isFinite(value) ? `×${formatNumber(factor, 2)}` : undefined}
            />
          );
        })}
      </ReadoutRow>
    </div>
  );
}

function Charts({ loops }: { loops: readonly AnalysedLoop[] }) {
  const { analysis } = loops[0]!;
  const { sweep, time, phase } = analysis;
  const cursor = useCursor(time, sweep.time.at(-1)!, (x) => usePage.setState({ time: sweep.time[instantAt(sweep.time, x)]! }));
  return (
    <div className={styles.scroll}>
      <div className={`panes ${styles.stabilityCharts}`}>
        <div className={styles.overBurn}>
          <MarginCharts loops={loops} cursor={cursor} />
        </div>
        <div className={styles.bode}>
          <BodeChart loops={loops} />
        </div>
        <div className={styles.step}>
          <StepChart loops={loops} />
        </div>
        <div className={styles.poles}>
          <PoleChart loops={loops} />
        </div>
        <div className={styles.budget}>
          {phase && !isWeak(sweep, instantAt(sweep.time, time)) ? (
            <PhaseTable phase={phase} />
          ) : (
            <EmptyState title={phase ? "Phase is not what is missing here" : "The nozzle does not answer at this moment"}>{phase && "The gains are too low to hold the rocket against the air. A quicker servo would not help."}</EmptyState>
          )}
        </div>
      </div>
    </div>
  );
}
