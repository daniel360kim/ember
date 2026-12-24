import { useMemo, useState, type ReactNode } from "react";
import { api } from "../../api/client";
import type { AeroRunSpec, VehicleSpec } from "../../api/specs";
import type { AeroSolution, Analysis, RunInfo } from "../../api/types";
import { href, navigate, useQueryParam } from "../../app/router";
import { runDuration, RunStatusLabel } from "../../domain/run";
import { RunProgress } from "../../domain/RunProgress";
import { formatDuration, plural } from "../../lib/format";
import { useQuery } from "../../state/query";
import { isActive, useRun } from "../../state/runs";
import { useVehicle } from "../../state/vehicle";
import {
  AeroIcon, Badge, Button, CheckIcon, EmptyState, ErrorIcon, IconButton, Menu, MoreIcon, Notice, ResetIcon, RunsIcon, SplitPane, StopIcon, TabPanel, Tabs, tip, toast,
} from "../../ui";
import styles from "./aero.module.css";
import { ConditionTable } from "./ConditionTable";
import { conditionName } from "./conditions";
import { Convergence, LiveConvergence } from "./Convergence";
import { DEG } from "./curves";
import { useCoefficients, useFlow, withoutDatabase, type FlowRun, type FlowRuns } from "./data";
import { FlowViewer, type FlowFacts } from "./FlowViewer";
import type { Flow } from "./flow";
import { Picture } from "./Picture";
import { Result, SolverFacts } from "./Result";
import { limitsOf, solverInfo, sourceName } from "./solvers";
import { adviceOf, databaseId, fitsShape, flyWith, flyWithRun } from "./sources";

/** One run of a flow solver: its progress, then every solution as a picture and in numbers. */
export function RunView({ id, list }: { id: string; list: FlowRuns }) {
  const { info, detail, error } = useRun(id);
  // It never changes, while details are fetched again whenever the state of the run does.
  const config = useMemo(() => (detail?.config ?? null) as unknown as AeroRunSpec | null, [detail === null]);
  // Details stay in the cache when a run is deleted; the list knows.
  const listed = list.runs.some((r) => r.info.id === id);
  const [seen, setSeen] = useState(listed);
  if (listed && !seen) setSeen(true);

  if (seen && !listed) {
    return (
      <EmptyState icon={AeroIcon} title="This run was deleted" actions={<Button onClick={() => navigate("aero")}>Show the coefficients</Button>}>
        A vehicle that uses its database keeps flying with it.
      </EmptyState>
    );
  }
  if (!info) {
    return (
      <EmptyState icon={error ? ErrorIcon : undefined} title={error ? "This run cannot be shown" : "Loading the run"}>
        {error?.message}
      </EmptyState>
    );
  }
  if (info.kind !== "aero") {
    return (
      <EmptyState icon={AeroIcon} title={`${info.name} is not a flow solution`}>
        <a href={href("runs", [id])}>Look at it among the runs</a>
      </EmptyState>
    );
  }
  const run: FlowRun = { info, found: list.runs.find((r) => r.info.id === id)?.found ?? null };
  return (
    <div className={styles.runView}>
      <Head run={run} />
      {isActive(info) && (
        <div className={styles.progress}>
          <RunProgress run={info} />
        </div>
      )}
      {info.error && (
        <Notice tone="danger" actions={<a href={href("runs", [id], { tab: "log" })}>Log</a>}>
          {info.error}
        </Notice>
      )}
      {isActive(info) || run.found?.solutions.length ? <Solutions run={run} config={config} /> : <NoSolution run={run} list={list} />}
    </div>
  );
}

function Head({ run }: { run: FlowRun }) {
  const { info, found } = run;
  const took = runDuration(info);
  const count = found?.solutions.length ?? 0;
  return (
    <header className={styles.head}>
      <h2 className="truncate">{info.name}</h2>
      {found?.solver && <Badge>{sourceName(found.solver)}</Badge>}
      <RunStatusLabel run={info} />
      <span className={`dim truncate ${styles.headFacts}`}>{!isActive(info) && count > 0 && `${plural(count, "condition")} in ${formatDuration(took)}`}</span>
      <div className={styles.headActions}>
        {isActive(info) ? <Stop info={info} /> : <Use run={run} />}
        <Menu
          align="end"
          trigger={<IconButton icon={MoreIcon} label="More actions" size="sm" />}
          items={[
            { label: "Run again with changes", icon: ResetIcon, onSelect: () => navigate("aero", ["new"], { from: info.id }) },
            { label: "Log, settings and files", icon: RunsIcon, onSelect: () => navigate("runs", [info.id]) },
          ]}
        />
      </div>
    </header>
  );
}

function Stop({ info }: { info: RunInfo }) {
  return (
    <Button size="sm" variant="danger" icon={StopIcon} onClick={() => void api.runs.stop(info.id).catch((error: unknown) => toast.error("The run could not be stopped", error))}>
      {info.status === "stopping" ? "Stop at once" : "Stop"}
    </Button>
  );
}

/** Puts the result into the flight model, or takes it out. */
function Use({ run }: { run: FlowRun }) {
  const { info, found } = run;
  const shape = useVehicle((s) => s.analysis?.geometry);
  const name = useVehicle((s) => s.draft?.name);
  const used = databaseId(useVehicle((s) => s.draft?.aero.database)) === info.id;
  if (!found?.database) return null;
  if (used) {
    return (
      <Button size="sm" icon={CheckIcon} onClick={() => flyWith(null)} {...tip("Click to fly with the built-in model alone again")}>
        In the flight model
      </Button>
    );
  }
  const fits = fitsShape(run, shape, name);
  const use = async () => {
    if (await flyWithRun(info)) toast.success(`${name} now flies with "${info.name}"`, { action: { label: "Show what changes", run: () => navigate("aero") } });
  };
  return (
    <span {...tip(fits ? "Corrects the built-in model wherever this run has samples" : "It was computed for another shape than the one on screen")}>
      <Button size="sm" disabled={!fits} onClick={() => void use()}>
        Use in the flight model
      </Button>
    </span>
  );
}

function NoSolution({ run: { info, found }, list }: { run: FlowRun; list: FlowRuns }) {
  const problem = found ? found.error : list.error;
  if (problem) {
    return (
      <EmptyState icon={ErrorIcon} title="The solutions could not be read" actions={<Button onClick={list.reload}>Try again</Button>}>
        {problem}
      </EmptyState>
    );
  }
  if (!found) return <EmptyState title="Loading the solutions" />;
  return (
    <EmptyState icon={AeroIcon} title="There is no solution">
      {info.status === "failed" ? "The solver failed before it had solved the first condition. The log says more." : "The run ended before the first condition was solved."}
    </EmptyState>
  );
}

type TabId = "flow" | "convergence";

function Solutions({ run, config }: { run: FlowRun; config: AeroRunSpec | null }) {
  const { info, found } = run;
  const [chosen, choose] = useQueryParam<string>("n", "");
  const [tab, setTab] = useQueryParam<TabId>("tab", "flow");
  const solutions = found?.solutions ?? [];
  // The newest one until somebody picks another, so that the picture follows the solver.
  const selected = solutions.find((s) => String(s.n) === chosen) ?? solutions.at(-1) ?? null;
  const { data, error } = useFlow(info.id, selected?.n ?? null);
  const solution = solutions.find((s) => s.n === data?.n) ?? null;
  const flow = error || !solution ? null : data!.flow;
  const active = isActive(info);
  const { iterates } = solverInfo(found?.solver ?? "auto");

  if (!selected) return iterates ? <LiveConvergence run={info.id} /> : <EmptyState icon={AeroIcon} title="Solving the first condition" />;
  const live = active && tab === "convergence";
  const pictures = (): ReactNode => {
    if (error) {
      return (
        <EmptyState icon={ErrorIcon} title="This solution cannot be shown">
          {error.message}
        </EmptyState>
      );
    }
    if (live) return <LiveConvergence run={info.id} />;
    if (!flow) return <EmptyState title="Loading the flow" />;
    return tab === "convergence" ? <Convergence flow={flow} /> : <FlowPicture run={run} config={config} flow={flow} solution={solution!} />;
  };
  const hasHistory = iterates && (active || (flow !== null && Object.keys(flow.history).length > 0));
  return (
    <div className={styles.solutions}>
      <SplitPane id="aero.inspector" size={316} min={260} max={520} fixed="second">
        {[
          <div key="picture" className={styles.stage}>
            {hasHistory && <Tabs className={styles.tabs} label="Views of the solution" tabs={[{ id: "flow", label: "Flow" }, { id: "convergence", label: active ? "Convergence, live" : "Convergence" }]} active={tab} onChange={setTab} />}
            <TabPanel className={styles.stageBody} label={tab === "flow" ? "Flow" : "Convergence"}>
              {pictures()}
            </TabPanel>
          </div>,
          <div key="numbers" className={styles.inspector}>
            <section className={styles.part}>
              <h3 className="section">Conditions</h3>
              <ConditionTable run={run} active={active} selected={selected} onSelect={(n) => choose(String(n))} />
            </section>
            {flow && <Numbers run={run} config={config} flow={flow} solution={solution!} />}
            {!active && <Worth run={info} />}
            {flow && tab === "flow" && hasPicture(flow) && <Picture flow={flow} />}
            {flow && <SolverFacts flow={flow} />}
          </div>,
        ]}
      </SplitPane>
    </div>
  );
}

/** Whether to fly with the result. */
function Worth({ run }: { run: RunInfo }) {
  const advice = adviceOf(run);
  if (!advice) return null;
  return (
    <section className={styles.part}>
      <h3 className="section">As a correction</h3>
      {advice.worse ? <Notice tone="warn">{advice.text}</Notice> : <p className={styles.remark}>{advice.text}</p>}
    </section>
  );
}

/** The vehicle a run was made for, as it was then. */
function useRunVehicle(run: string, config: AeroRunSpec | null): { spec: VehicleSpec | null; analysis: Analysis | null } {
  const spec = config && typeof config.vehicle === "object" ? config.vehicle : null;
  const { data } = useQuery(spec && `aero:vehicle:${run}`, () => api.vehicles.analyze(spec!));
  return { spec, analysis: data };
}

interface SolutionProps {
  run: FlowRun;
  config: AeroRunSpec | null;
  flow: Flow;
  solution: AeroSolution;
}

/** The built-in model at the condition of a solution, and the force that belongs to a coefficient of one, N. */
function useBuiltIn({ run, config, flow }: SolutionProps) {
  const { spec } = useRunVehicle(run.info.id, config);
  const { data } = useCoefficients(
    spec && config ? { spec: withoutDatabase(spec), machs: [flow.mach], alphasDeg: [Number((flow.alpha * DEG).toFixed(4))], altitude: config.altitude } : null,
  );
  const diameter = run.found?.ref_diameter;
  const force = data && diameter ? (0.5 * data.air.density * (flow.mach * data.air.sound_speed) ** 2 * Math.PI * diameter ** 2) / 4 : null;
  return { builtIn: data, force };
}

function Numbers(props: SolutionProps) {
  const { run, flow, solution } = props;
  const { builtIn, force } = useBuiltIn(props);
  return (
    <section className={styles.part}>
      <h3 className="section">{conditionName(flow)}</h3>
      <Result flow={flow} limits={limitsOf(run.found?.solver, flow.source)} cp={solution.cp} builtIn={builtIn} force={force} />
    </section>
  );
}

function FlowPicture(props: SolutionProps) {
  const { run, config, flow, solution } = props;
  const { analysis } = useRunVehicle(run.info.id, config);
  const { force } = useBuiltIn(props);
  if (!hasPicture(flow)) {
    return (
      <EmptyState icon={AeroIcon} title="No picture was kept">
        This solution consists of its coefficients only.
      </EmptyState>
    );
  }
  const largest = (name: "ca" | "cn") => Math.max(0, ...run.found!.solutions.map((s) => Math.abs(s[name] ?? 0)));
  const newton = (coefficient: number | null) => (force === null || coefficient === null ? null : force * coefficient);
  const facts: FlowFacts = {
    length: analysis?.length ?? topOf(flow), diameter: run.found!.ref_diameter ?? 0.1 * topOf(flow), cg: analysis?.cg.loaded ?? null, cp: solution.cp,
    normalForce: newton(flow.cn), axialForce: newton(flow.ca), largest: { ca: largest("ca"), cn: largest("cn") },
  };
  return <FlowViewer flow={flow} facts={facts} run={run.info.id} imageName={`${run.info.name} ${flow.mach} ${(flow.alpha * DEG).toFixed(0)}`} />;
}

const hasPicture = (flow: Flow): boolean => flow.surface !== null || flow.slices.length > 0;

/** Station of the nose, as far as the picture tells. */
function topOf({ surface }: Flow): number {
  let top = 0;
  if (surface) for (let i = 2; i < surface.vertices.length; i += 3) top = Math.max(top, surface.vertices[i]!);
  return top || 1;
}
