import { href } from "../../app/router";
import type { Tool } from "../../api/types";
import { ofSeveralVehicles, runKind, RunStatusLabel } from "../../domain/run";
import { formatAgo } from "../../lib/format";
import { useMeta } from "../../state/catalog";
import { useRuns } from "../../state/runs";
import { useVehicle } from "../../state/vehicle";
import { ArrowRightIcon, ErrorIcon, Panel, Progress } from "../../ui";
import { hasPage } from "../registry";
import { nextSteps } from "./next";
import styles from "./overview.module.css";

export function NextSteps() {
  const vehicle = useVehicle((s) => s.draft);
  const errors = useVehicle((s) => s.errors);
  const runs = useRuns();
  const steps = nextSteps({ vehicle, errors, runs, hasPage });
  if (steps.length === 0) return null;
  return (
    <Panel title="Next" flush>
      {steps.map((step) => (
        <a key={step.id} href={href(step.page, step.args, step.query)} className={styles.step}>
          <span className={styles.stepTitle}>
            {step.problem && <ErrorIcon size={14} />}
            <span className="truncate">{step.title}</span>
          </span>
          <ArrowRightIcon size={14} />
          <span className={styles.stepText}>{step.text}</span>
        </a>
      ))}
    </Panel>
  );
}

const RECENT = 8;

export function RecentRuns() {
  const runs = useRuns();
  const several = ofSeveralVehicles(runs.slice(0, RECENT));
  return (
    <Panel title="Recent runs" flush actions={runs.length > 0 && <a href={href("runs")}>All {runs.length}</a>}>
      {runs.slice(0, RECENT).map((run) => {
        const { icon: IconShape } = runKind(run);
        return (
          <a key={run.id} href={href("runs", [run.id])} className={styles.run}>
            <IconShape size={14} />
            <span className="truncate">
              {run.name}
              {several && <span className="dim"> {run.vehicle}</span>}
            </span>
            {run.status === "running" ? (
              <span className={styles.runProgress}>
                <Progress value={run.progress} label={`Progress of ${run.name}`} />
              </span>
            ) : (
              <RunStatusLabel run={run} />
            )}
            <time dateTime={run.created}>{formatAgo(run.created)}</time>
          </a>
        );
      })}
      {runs.length === 0 && <p className={styles.quiet}>Flights, trainings and other jobs will be listed here.</p>}
    </Panel>
  );
}

const TOOLS: Record<Tool, string> = { cad: "CAD import", gmsh: "Gmsh mesher", su2: "SU2 flow solver", compiler: "C++ compiler", onnx: "ONNX export", gymnasium: "Gymnasium" };

export function System() {
  const { data } = useMeta();
  if (!data) return null;
  const tools = Object.entries(TOOLS) as [Tool, string][];
  const names = (found: boolean) => tools.filter(([tool]) => data.tools[tool] === found).map(([, name]) => name);
  return (
    <Panel title="System">
      <dl className={styles.system}>
        <dt>Workspace</dt>
        <dd className="num">{data.workspace}</dd>
        <dt>Computes on</dt>
        <dd>{data.devices.join(", ")}</dd>
        <dt>Available</dt>
        <dd>{names(true).join(", ") || "none of the optional tools"}</dd>
        {names(false).length > 0 && (
          <>
            <dt>Not installed</dt>
            <dd>{names(false).join(", ")}</dd>
          </>
        )}
        <dt>Version</dt>
        <dd>
          {data.version}, torch {data.torch}
        </dd>
      </dl>
    </Panel>
  );
}
