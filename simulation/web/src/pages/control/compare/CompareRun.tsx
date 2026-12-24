import { useMemo } from "react";
import type { EvaluationSpec, VehicleSpec } from "../../../api/specs";
import type { RunInfo } from "../../../api/types";
import { navigate, useQueryParam } from "../../../app/router";
import { LineChart, type LineSeries } from "../../../charts";
import { formatNumber, sentence } from "../../../lib/format";
import { isActive, useRun } from "../../../state/runs";
import { useVehicle } from "../../../state/vehicle";
import { Button, CheckIcon, EmptyState, ErrorIcon, StatusDot, tip, toast, useCommands } from "../../../ui";
import styles from "../control.module.css";
import { JobHead } from "../jobs/JobHead";
import { TiltBands } from "../jobs/TiltBands";
import { startFrom, usePage } from "../page";
import { useComparison, type Comparison } from "./comparison";
import { Differences } from "./Differences";
import { Failures } from "./Failures";
import { Ranking } from "./Ranking";
import { cumulative, headline, ranked, type Ranked } from "./ranking";

type Config = EvaluationSpec & { vehicle: VehicleSpec };

/** A comparison: the ranking, how sure it is, how the tilts differ, and where each controller fails. */
export function CompareRun({ run }: { run: RunInfo }) {
  const { detail } = useRun(run.id);
  const { data, error } = useComparison(run);
  const active = isActive(run);
  const repeat = () => {
    const config = detail?.config as unknown as Config | undefined;
    if (!config) return;
    const { flights, initial_tilt_deg: tiltDeg, max_tilt_deg: lostDeg, environment, dispersions } = config;
    usePage.setState((s) => ({
      comparing: { ...s.comparing, flights, tiltDeg, lostDeg, name: "" },
      conditions: { wind: environment.wind.model === "none" ? 0 : environment.wind.speed, turbulence: environment.turbulence.intensity, dispersions },
    }));
    navigate("control", [], { view: "compare" });
  };
  return (
    <div className={styles.jobRun}>
      <JobHead run={run} view="compare" onRepeat={repeat} />
      {data && data.flights > 0 ? (
        <Results comparison={data} active={active} />
      ) : (
        <EmptyState icon={!active && error ? ErrorIcon : undefined} title={active ? "The first flights are in the air" : error ? "There is no result" : "Loading the result"}>
          {active ? "Results appear after the first hundred flights of every controller." : error && (run.status === "failed" ? "The comparison failed before the first flights were over." : sentence(error.message))}
        </EmptyState>
      )}
    </div>
  );
}

/** The controller looked at: the one that was clicked, else the winner. */
function usePicked(all: readonly Ranked[]): [Ranked | undefined, (name: string) => void] {
  const [name, pick] = useQueryParam<string>("pick", "");
  return [all.find((r) => r.contender.name === name) ?? all[0], pick];
}

function Results({ comparison, active }: { comparison: Comparison; active: boolean }) {
  const all = useMemo(() => ranked(comparison), [comparison]);
  const [picked, pick] = usePicked(all);
  const { sure, title, text } = headline(comparison);
  const bands = useMemo(() => all.map(({ contender, color }) => ({ contender, label: contender.name, color })), [all]);
  return (
    <>
      <div className={styles.outcome}>
        <StatusDot tone={active ? "accent" : sure ? "ok" : "neutral"}>
          <strong>{title}</strong>
        </StatusDot>
        <p>
          {text} {active && "More flights are under way."}
        </p>
      </div>
      <div className={styles.jobScroll}>
        <div className={`panes ${styles.comparison}`}>
          <div className={styles.ranking}>
            <Ranking comparison={comparison} all={all} picked={picked!} onPick={pick} />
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

const PERCENT = { unit: "", display_unit: "%", display_scale: 100 };
const NONE: number[] = [];
const WHOLE: [number, number] = [0, 1];

/** How many flights have less tilt than any given one. It is read where the best controller has nineteen of twenty. */
function Shares({ comparison, all }: { comparison: Comparison; all: readonly Ranked[] }) {
  const series = useMemo(
    () => all.map(({ contender: { name }, color }): LineSeries => ({ id: name, label: name, ...cumulative(comparison.results[name]!.tilt_rms_deg!), unit: PERCENT, color })),
    [comparison, all],
  );
  const { range, read, markers } = useMemo(() => {
    const p95 = all.map(({ contender }) => contender.numbers.tilt_rms_deg?.p95 ?? 0);
    const read = p95[0]!;
    // One hopeless flight would press all others against the axis.
    return { range: [0, 1.25 * Math.max(...p95) || 1] satisfies [number, number], read, markers: [{ x: read, label: `${formatNumber(read, 2)}°` }] };
  }, [all]);
  return <LineChart title="Flights with less RMS tilt" height="fill" x={NONE} xLabel="RMS tilt (°)" xRange={range} yRange={WHOLE} series={series} markers={markers} readAt={read} compactLegend />;
}

/** Puts the controller looked at into the form. */
export function UseContender({ run }: { run: RunInfo }) {
  const { detail } = useRun(run.id);
  const { data } = useComparison(run);
  const [picked] = usePicked(useMemo(() => (data ? ranked(data) : []), [data]));
  const open = useVehicle((s) => s.draft?.name);
  const config = detail?.config as unknown as Config | undefined;
  const other = config && config.vehicle.name !== open ? `The comparison was about ${config.vehicle.name}` : null;
  const reason = !picked || !config ? "There is no result yet" : other;
  const use = () => {
    const { name } = picked!.contender;
    const contender = config!.contenders.find((c) => c.name === name)!;
    const undo = startFrom({ preset: null, name, design: { controller: contender.controller, estimator: contender.estimator ?? config!.estimator } });
    navigate("control");
    toast.success(`${name} is in the form`, { action: { label: "Undo", run: undo } });
  };
  useCommands([{ id: "control.use", section: "Control", title: "Go on with the controller that is marked", icon: CheckIcon, disabled: reason !== null, run: use }]);
  return (
    <span {...tip(reason ?? "Goes on with the controller that is marked in the table")}>
      <Button variant="primary" icon={CheckIcon} disabled={reason !== null} onClick={use}>
        <span className={styles.useName}>Use {picked?.contender.name ?? "the best"}</span>
      </Button>
    </span>
  );
}
