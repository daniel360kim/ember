import { useMemo, useState, type KeyboardEvent } from "react";
import { ApiError, api } from "../../api/client";
import type { AeroRunSpec } from "../../api/specs";
import type { FieldError, JsonSchema, Meta } from "../../api/types";
import { href, navigate } from "../../app/router";
import { runDuration } from "../../domain/run";
import { SchemaForm } from "../../form";
import { emptyValue, shapeOf } from "../../form/schema";
import { cx } from "../../lib/dom";
import { formatDuration, plural } from "../../lib/format";
import { useMeta, useSchemas } from "../../state/catalog";
import { isActive, useRun } from "../../state/runs";
import { useVehicle } from "../../state/vehicle";
import { AeroIcon, Badge, Button, EmptyState, Field, Notice, Segmented, TextField, toast, useCommands } from "../../ui";
import { hasPage } from "../registry";
import styles from "./aero.module.css";
import { topMach } from "./curves";
import type { FlowRun } from "./data";
import { setPage, usePage } from "./page";
import {
  CFD_METHODS, conditionCount, conditionProblems, firstConditions, INSTALLATION, methodOf, missingTools, runConfig, solverInfo, SOLVERS, suggestedName, switchSolver, type RunSetup, type SolverId, type SolverInfo,
} from "./solvers";

const LABELS = {
  machs: "Mach numbers", alphas_deg: "Angles of attack", phis_deg: "Roll angles", cells_per_diameter: "Cells across the body", max_steps: "Iteration limit",
  panels: "Panels", turbulence: "Turbulence model", refine: "Mesh refinement", ranks: "Processes", save_database: "Write a database",
};

/** Sets up and starts a flow solution. `from`: a run to start out from. */
export function NewRun({ from, runs }: { from: string | undefined; runs: readonly FlowRun[] }) {
  const { data: schemas, error } = useSchemas();
  const analysis = useVehicle((s) => s.analysis);
  const old = useRun(from ?? null);
  if (error) return <EmptyState title="The settings could not be loaded">{error.message}</EmptyState>;
  if (!schemas || !analysis || (from && !old.detail && !old.error)) return <EmptyState title="Loading" />;
  const top = topMach(analysis);
  return <Setup key={from ?? ""} schema={schemas.aero} top={top} start={old.detail ? withoutVehicle(old.detail.config as unknown as AeroRunSpec) : null} runs={runs} />;
}

function withoutVehicle({ vehicle: _, ...setup }: AeroRunSpec): RunSetup {
  return setup;
}

function freshSetup(schema: JsonSchema, top: number): RunSetup {
  const defaults = withoutVehicle(emptyValue(shapeOf(schema)) as AeroRunSpec);
  return { ...defaults, name: "", ...firstConditions(solverInfo(defaults.solver), top) };
}

interface SetupProps {
  schema: JsonSchema;
  /** Mach number the vehicle gets to. */
  top: number;
  /** Settings of the run to repeat. */
  start: RunSetup | null;
  runs: readonly FlowRun[];
}

function Setup({ schema, top, start, runs }: SetupProps) {
  const { setup: kept } = usePage();
  const [repeated, setRepeated] = useState(start);
  const setup = repeated ?? kept ?? freshSetup(schema, top);
  const [refused, setRefused] = useState<FieldError[]>([]);
  const [busy, setBusy] = useState(false);
  const { data: meta } = useMeta();
  const draft = useVehicle((s) => s.draft)!;
  const dirty = useVehicle((s) => s.dirty);
  const invalid = useVehicle((s) => s.errors.length > 0);

  const change = (next: RunSetup) => {
    setRepeated(null);
    setPage({ setup: next });
    setRefused([]);
  };
  const solver = solverInfo(setup.solver);
  const config = runConfig(setup, draft.name);
  const missing = missingTools(solver, meta?.tools);
  const problems = conditionProblems(config);
  const errors = useMemo(() => [...problems, ...refused], [JSON.stringify(problems), refused]);
  const ready = !invalid && !busy && missing.length === 0 && problems.length === 0;

  const run = async () => {
    setBusy(true);
    try {
      const { id } = await api.runs.create("aero", { ...config, vehicle: draft });
      setPage({ setup: { ...setup, name: "" } });
      navigate("aero", [id]);
    } catch (error) {
      setBusy(false);
      if (error instanceof ApiError && error.errors.length > 0) setRefused(error.errors);
      else toast.error("The run could not be started", error);
    }
  };
  useCommands([{ id: "aero.start", section: "Aerodynamics", title: "Start solving", icon: AeroIcon, keys: "mod+enter", disabled: !ready, run: () => void run() }]);

  return (
    <div className={styles.setup}>
      <div className={styles.setupBody}>
        <h2>Solve the flow around {draft.name}</h2>
        <SolverPicker value={solver} meta={meta} onChange={(next) => change(switchSolver(setup, next, top))} />
        {solver.id === "auto" && (
          <Field label="Method" help="Euler works at any speed. Lattice Boltzmann, up to Mach 0.3, takes about ten times as long and does better on bodies without fins.">
            {() => <Segmented label="Method" className={styles.method} options={CFD_METHODS} value={methodOf(setup.solver)} onChange={(id) => change({ ...setup, solver: id })} />}
          </Field>
        )}
        {missing.map((tool) => (
          <Notice key={tool} tone="warn">
            {INSTALLATION[tool]}
          </Notice>
        ))}
        <Settings schema={schema} solver={solver} setup={setup} suggestion={suggestedName(setup, draft.name)} devices={meta?.devices ?? []} errors={errors} onChange={change} />
      </div>
      <footer className={styles.setupFooter}>
        <div>
          {invalid ? (
            <span className={styles.refusal}>
              The design is not valid. {hasPage("design") ? <a href={href("design")}>Correct it first</a> : "Correct it first."}
            </span>
          ) : (
            <>
              {plural(conditionCount(config), "flow")} to solve, around the design as it is on screen{dirty && ", unsaved changes included"}. <span className="dim">{lastTime(runs, setup.solver)}</span>
            </>
          )}
        </div>
        <Button variant="quiet" onClick={() => navigate("aero")}>
          Cancel
        </Button>
        <Button variant="primary" icon={AeroIcon} disabled={!ready} busy={busy} onClick={() => void run()}>
          Start
        </Button>
      </footer>
    </div>
  );
}

/** How long the last complete run with a solver took. */
function lastTime(runs: readonly FlowRun[], solver: SolverId): string {
  const last = runs.find(({ info, found }) => found?.solver && methodOf(found.solver) === methodOf(solver) && !isActive(info) && info.status === "done" && found.solutions.length > 0);
  return last ? `Last time this solver took ${formatDuration(runDuration(last.info))} for ${last.found!.solutions.length}.` : "";
}

// --- choice of the solver -----------------------------------------------------------------------------

function SolverPicker({ value, meta, onChange }: { value: SolverInfo; meta: Meta | null; onChange: (solver: SolverInfo) => void }) {
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[event.key];
    if (!step) return;
    event.preventDefault();
    const next = (SOLVERS.indexOf(value) + step + SOLVERS.length) % SOLVERS.length;
    onChange(SOLVERS[next]!);
    (event.currentTarget.children[next] as HTMLElement).focus();
  };
  return (
    <div role="radiogroup" aria-label="Solver" className={styles.solvers} onKeyDown={onKeyDown}>
      {SOLVERS.map((solver) => {
        const chosen = solver === value;
        const absent = missingTools(solver, meta?.tools).length > 0;
        return (
          <button key={solver.id} type="button" role="radio" aria-checked={chosen} tabIndex={chosen ? 0 : -1} className={cx(styles.solver, absent && styles.absent)} onClick={() => onChange(solver)}>
            <span className={styles.radio} />
            <span className={styles.solverName}>{solver.name}</span>
            <span className={styles.solverTime}>{absent ? <Badge>Not installed</Badge> : solver.time}</span>
            <span className={styles.solverPurpose}>{solver.purpose}</span>
          </button>
        );
      })}
    </div>
  );
}

// --- settings --------------------------------------------------------------------------------------------

interface SettingsProps {
  schema: JsonSchema;
  solver: SolverInfo;
  setup: RunSetup;
  /** Name of the run when the field stays empty. */
  suggestion: string;
  devices: readonly string[];
  errors: readonly FieldError[];
  onChange: (setup: RunSetup) => void;
}

function Settings({ schema, solver, setup, suggestion, devices, errors, onChange }: SettingsProps) {
  // The form leaves out what the solver has no use for.
  const omit = useMemo(
    () => Object.keys(schema.properties ?? {}).filter((name) => !(solver.fields as readonly string[]).includes(name) || (name === "device" && devices.length < 2)),
    [schema, solver, devices],
  );
  const choices = useMemo(() => ({ device: devices.map((d) => ({ value: d, label: d })) }), [devices]);
  return (
    <div className={styles.settings}>
      <Field label="Name" className={styles.runTitle}>
        {(id) => <TextField id={id} value={setup.name} placeholder={suggestion} onChange={(name) => onChange({ ...setup, name })} />}
      </Field>
      <p className="dim">Several values are separated by commas; 0:2:10 stands for 0, 2, 4, 6, 8 and 10.</p>
      <SchemaForm schema={schema} value={setup} onChange={onChange} errors={errors} omit={omit} lead={solver.fields as readonly string[]} labels={LABELS} choices={choices} />
    </div>
  );
}

