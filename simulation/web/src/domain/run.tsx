import type { PageId } from "../app/router";
import type { RunInfo, RunKind, RunStatus } from "../api/types";
import { humanize } from "../lib/format";
import { AeroIcon, CalibrateIcon, CompareIcon, DesignIcon, FlyIcon, RunsIcon, SlidersIcon, TrainIcon, type Icon } from "../ui/icons";
import { StatusDot, type Tone } from "../ui/Status";

interface KindInfo {
  label: string;
  icon: Icon;
  /** Where such runs are started and looked at. */
  page: PageId | null;
}

export const RUN_KINDS: Record<RunKind, KindInfo> = {
  flight: { label: "Flight", icon: FlyIcon, page: "fly" },
  train: { label: "Training", icon: TrainIcon, page: "train" },
  aero: { label: "Aerodynamics", icon: AeroIcon, page: "aero" },
  evaluate: { label: "Comparison", icon: CompareIcon, page: "control" },
  tune: { label: "Tuning", icon: SlidersIcon, page: "control" },
  calibrate: { label: "Calibration", icon: CalibrateIcon, page: "calibrate" },
  optimize: { label: "Design study", icon: DesignIcon, page: "design" },
};

/** Kind of a run. The folder may hold runs of another version of Ember, with kinds this one does not know. */
export const runKind = (run: Pick<RunInfo, "kind">): KindInfo => RUN_KINDS[run.kind] ?? { label: humanize(run.kind), icon: RunsIcon, page: null };

/** Whether a list of runs has to say which vehicle each is about. */
export const ofSeveralVehicles = (runs: readonly Pick<RunInfo, "vehicle">[]): boolean => new Set(runs.flatMap((run) => run.vehicle ?? [])).size > 1;

const STATUS: Record<RunStatus, { label: string; tone: Tone }> = {
  queued: { label: "Queued", tone: "neutral" },
  running: { label: "Running", tone: "accent" },
  stopping: { label: "Stopping", tone: "warn" },
  done: { label: "Done", tone: "ok" },
  stopped: { label: "Stopped", tone: "neutral" },
  failed: { label: "Failed", tone: "danger" },
};

export function RunStatusLabel({ run }: { run: Pick<RunInfo, "status"> }) {
  const { label, tone } = STATUS[run.status];
  return (
    <StatusDot tone={tone} pulse={run.status === "running" || run.status === "stopping"}>
      {label}
    </StatusDot>
  );
}

/** Seconds a run has taken so far, or took. */
export function runDuration(run: RunInfo, now = Date.now()): number | null {
  if (!run.started) return null;
  return ((run.ended ? Date.parse(run.ended) : now) - Date.parse(run.started)) / 1000;
}

/** Seconds until a running job is done if it keeps its pace; null while that is a guess. */
export function timeLeft(run: RunInfo, now = Date.now()): number | null {
  const elapsed = runDuration(run, now);
  if (run.status !== "running" || elapsed === null || run.progress < 0.02 || elapsed < 5) return null;
  return (elapsed * (1 - run.progress)) / run.progress;
}
