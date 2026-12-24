import type { AeroDatabaseFile, AeroSample } from "../../api/types";
import { href, navigate } from "../../app/router";
import { RunStatusLabel } from "../../domain/run";
import { cx } from "../../lib/dom";
import { plural } from "../../lib/format";
import { SERIES } from "../../lib/theme";
import { isActive } from "../../state/runs";
import { useVehicle } from "../../state/vehicle";
import { Badge, Button, Checkbox, IconButton, Notice, PlusIcon, Progress, Section, Select, tip, type SelectOption } from "../../ui";
import styles from "./aero.module.css";
import { DEG, distinct } from "./curves";
import { useDatabases, type FlowRun, type FlowRuns } from "./data";
import { conditionsText, sourceName } from "./solvers";
import { databaseId, databaseLabel, effectOf, fitsShape, flyWith, flyWithRun, toggleSource } from "./sources";

interface SourcesPaneProps {
  list: FlowRuns;
  /** Colours of the runs drawn in the charts. */
  colors: ReadonlyMap<string, string>;
  /** What the rest of the page shows: the charts, a run, or the form for a new one. */
  open: { page: "coefficients" | "new" } | { page: "run"; id: string };
}

/** Where aerodynamic data come from: the model that flies and the flow solutions. It is the legend of the charts as well. */
export function SourcesPane({ list, colors, open }: SourcesPaneProps) {
  const { runs, loading, error, reload } = list;
  const shape = useVehicle((s) => s.analysis?.geometry);
  const name = useVehicle((s) => s.draft?.name);
  const used = databaseId(useVehicle((s) => s.draft?.aero.database));
  const listed = loading ? [] : runs;
  const own = listed.filter((r) => shape === undefined || fitsShape(r, shape, name)); // nothing is sorted out before the shape is known
  const others = listed.filter((r) => !own.includes(r));
  const row = (run: FlowRun) => (
    <RunRow
      key={run.info.id}
      run={run}
      color={colors.get(run.info.id)}
      selected={open.page === "run" && open.id === run.info.id}
      tickable={open.page === "coefficients"}
      used={used === run.info.id}
      vehicle={others.includes(run) ? run.found?.vehicle : undefined}
    />
  );
  return (
    <div className={styles.sources}>
      <a className={styles.entry} href={href("aero")} aria-current={open.page === "coefficients" ? "page" : undefined}>
        <span className={styles.lineKey} style={{ background: SERIES[0] }} />
        Coefficients
      </a>
      <Correction runs={runs} />
      <header className={styles.listHeader}>
        <h2 className="section">Flow solutions</h2>
        {open.page !== "new" && <IconButton icon={PlusIcon} label="Solve another flow" size="sm" onClick={() => navigate("aero", ["new"])} />}
      </header>
      {error && (
        <Notice tone="danger" actions={<Button size="sm" onClick={reload}>Try again</Button>}>
          The results could not be loaded. {error}
        </Notice>
      )}
      {own.length > 0 ? <ul>{own.map(row)}</ul> : !loading && !error && <p className={styles.nothing}>{others.length > 0 ? "None for this shape yet." : NO_RUNS}</p>}
      {others.length > 0 && (
        <Section title="Other shapes" meta={String(others.length)} className={styles.others} defaultOpen={open.page === "run" && others.some((r) => r.info.id === open.id)}>
          <ul>{others.map(row)}</ul>
        </Section>
      )}
    </div>
  );
}

const NO_RUNS = "None yet. Solving the flow around the actual shape shows how far the built-in model can be trusted.";

interface RunRowProps {
  run: FlowRun;
  /** While its samples are in the charts. */
  color: string | undefined;
  selected: boolean;
  /** Offers to draw it or not; pointless while no chart is in sight. */
  tickable: boolean;
  /** The vehicle flies with it. */
  used: boolean;
  /** Name of the vehicle, if it is not the current shape. */
  vehicle?: string;
}

function RunRow({ run: { info, found }, color, selected, tickable, used, vehicle }: RunRowProps) {
  const count = found?.samples.length ?? 0;
  // What the name says already is left out.
  const known = [vehicle, found?.solver && sourceName(found.solver)].filter((part) => part && !info.name.includes(part));
  const origin = [...known, conditionsText(found?.machs, found?.alphas_deg, true)].filter(Boolean).join(", ");
  return (
    <li className={cx(styles.run, tickable && styles.tickable)} data-selected={selected || undefined}>
      {tickable && <Checkbox hideLabel label={`Show ${info.name} in the charts`} checked={color !== undefined} disabled={count === 0} onChange={(on) => toggleSource(info.id, on)} />}
      <a href={href("aero", [info.id])} aria-current={selected ? "page" : undefined}>
        <span className={styles.dotKey} style={{ background: color }} data-off={color === undefined || undefined} />
        <span className="truncate">{info.name}</span>
        <span className={cx("truncate", styles.runMeta)} {...tip(origin)}>
          {origin}
        </span>
      </a>
      <span className={styles.runState}>
        {info.status === "running" ? (
          <span className={styles.runProgress}>
            <Progress value={info.progress} label={`Progress of ${info.name}`} />
          </span>
        ) : isActive(info) || info.status === "failed" ? (
          <RunStatusLabel run={info} />
        ) : (
          used && <Badge>In use</Badge>
        )}
      </span>
    </li>
  );
}

// --- what corrects the built-in model -----------------------------------------------------------------

const NONE = "";

/** Chooses the database the vehicle flies with, among the results of runs and the files of the workspace that were made for its shape. */
function Correction({ runs }: { runs: readonly FlowRun[] }) {
  const { data: files } = useDatabases();
  const file = useVehicle((s) => s.draft?.aero.database ?? null);
  const analysis = useVehicle((s) => s.analysis);
  const used = databaseId(file);
  // The flight model leaves out what was computed for another shape. One in use is listed all the same.
  const fits = (id: string, geometry: string | null | undefined) => id === used || !geometry || geometry === analysis?.geometry;

  const finished = runs.filter(({ info, found }) => found?.database && fits(info.id, found.geometry));
  const loose = (files ?? []).filter((f) => !f.error && fits(f.id, f.geometry) && !runs.some((r) => r.info.id === f.id));
  const hint = (samples: readonly AeroSample[] = []) => plural(samples.length, "sample");
  const options: SelectOption<string>[] = [
    { value: NONE, label: "Nothing" },
    ...finished.map(({ info, found }) => ({ value: info.id, label: info.name, hint: hint(found!.samples), group: "Flow solutions" })),
    ...loose.map((f) => ({ value: f.id, label: databaseLabel(f.id), hint: hint(f.samples), group: "Files in configs/aero" })),
  ];
  if (used && !options.some((o) => o.value === used)) options.push({ value: used, label: databaseLabel(used), group: files ? "Not in the workspace" : undefined });

  const choose = (id: string) => {
    const chosen = finished.find((r) => r.info.id === id);
    if (id === NONE) flyWith(null);
    else if (chosen) void flyWithRun(chosen.info);
    else flyWith(files!.find((f) => f.id === id)!.file);
  };
  return (
    <div className={styles.correction}>
      Built-in model, corrected by
      <Select size="sm" options={options} value={used ?? NONE} onChange={choose} aria-label="Database that corrects the built-in model" />
      {used && <CorrectionNote entry={files?.find((f) => f.id === used)} rerun={runs.some((r) => r.info.id === used) ? used : null} />}
    </div>
  );
}

/** What the database in use covers, or why the flight model leaves it out. */
function CorrectionNote({ entry, rerun }: { entry: AeroDatabaseFile | undefined; rerun: string | null }) {
  const analysis = useVehicle((s) => s.analysis);
  const problem = analysis?.aero_database?.problem;
  if (problem) {
    const stale = entry?.geometry && entry.geometry !== analysis.geometry;
    return (
      <Notice tone="warn">
        {stale ? "The shape has changed since this was computed. The flight model leaves it out until it is computed again." : `The flight model leaves it out: ${problem}`}
        {stale && (
          <p>
            <a href={href("aero", ["new"], { from: rerun })}>Solve the flow again</a>
          </p>
        )}
      </Notice>
    );
  }
  if (!entry?.samples) return null;
  const { samples } = entry;
  return (
    <p className={styles.note}>
      {conditionsText(distinct(samples.map((s) => s.mach), 3), distinct(samples.map((s) => s.alpha * DEG), 1))}. {effectOf(samples)}
    </p>
  );
}
