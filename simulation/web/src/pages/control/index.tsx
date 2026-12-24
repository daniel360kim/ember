import { useMemo, type ReactNode } from "react";
import type { VehicleSpec } from "../../api/specs";
import type { Schemas } from "../../api/types";
import { href, navigate, useQueryParam, useRoute } from "../../app/router";
import { changesBetween } from "../../domain/changes";
import { isSteered } from "../../domain/controllers";
import { NoVehicle } from "../../domain/NoVehicle";
import { useSchemas } from "../../state/catalog";
import { useRun } from "../../state/runs";
import { useVehicle } from "../../state/vehicle";
import { Button, EmptyState, ErrorIcon, GimbalIcon, IconButton, Page, SlidersIcon, SplitPane, TabPanel, Tabs, useCommands, type Tab } from "../../ui";
import { hasPage } from "../registry";
import { CompareSetup, StartComparison } from "./compare/CompareSetup";
import { UseContender } from "./compare/UseContender";
import styles from "./control.module.css";
import { useDrawn } from "./data";
import { DesignPane } from "./design/DesignPane";
import { FlyWith } from "./design/FlyWith";
import { designText } from "./design/kinds";
import { JobView } from "./jobs/JobView";
import { usePage, useSetup, type Setup } from "./page";
import { StabilityView } from "./stability/StabilityView";
import { TrialView } from "./trial/TrialView";
import { TakeOver } from "./tune/TakeOver";
import { StartTuning, TuneSetup } from "./tune/TuneSetup";

type View = "stability" | "try" | "tune" | "compare";

const TABS: Tab<View>[] = [
  { id: "stability", label: "Stability" },
  { id: "try", label: "Try it" },
  { id: "tune", label: "Auto-tune" },
  { id: "compare", label: "Compare" },
];

/** Chooses, understands and tunes the controller that steers the rocket. */
export default function ControlPage() {
  const [run] = useRoute().args;
  const vehicle = useVehicle((s) => s.draft);
  const { data: schemas, error } = useSchemas();
  const setup = useSetup();
  const job = run ? <JobView id={run} /> : null;
  if (!vehicle) return <Page title="Control">{job ?? <NoVehicle>This page designs the controller that keeps a rocket upright with its nozzle, and tests it.</NoVehicle>}</Page>;
  if (error) {
    return (
      <Page title="Control">
        <EmptyState icon={ErrorIcon} title="The settings could not be loaded">{error.message}</EmptyState>
      </Page>
    );
  }
  if (!isSteered(vehicle)) {
    return (
      <Page title="Control" detail={vehicle.name}>
        {job ?? (
          <EmptyState icon={GimbalIcon} title="Nothing steers the thrust" actions={hasPage("design") && <Button onClick={() => navigate("design", [], { view: "steering" })}>Add a gimbal</Button>}>
            {vehicle.name} has no motor on a gimbal, so there is nothing a controller could move.
          </EmptyState>
        )}
      </Page>
    );
  }
  if (!schemas || !setup) return <Page title="Control">{null}</Page>;
  return <Workbench vehicle={vehicle} setup={setup} schemas={schemas} run={run ?? null} job={job} />;
}

interface WorkbenchProps {
  vehicle: VehicleSpec;
  setup: Setup;
  schemas: Schemas;
  /** A search or a comparison that is looked at, and its view. */
  run: string | null;
  job: ReactNode;
}

function Workbench({ vehicle, setup, schemas, run, job }: WorkbenchProps) {
  const [chosen, choose] = useQueryParam<View>("view", "stability");
  const { query } = useRoute();
  const { info } = useRun(run);
  const { paneShown, refused } = usePage();
  const invalid = useVehicle((s) => s.errors.length > 0);
  const { design, origin } = setup;
  const narrow = innerWidth < 1180;
  const shown = paneShown ?? !(narrow && run !== null);
  const changes = useMemo(() => changesBetween(schemas.mission, origin.design, design), [schemas, origin, design]);
  const drawn = useDrawn(design, designText(design.controller));
  const toggle = () => usePage.setState({ paneShown: !shown });
  useCommands([{ id: "control.pane", section: "Control", title: shown ? "Hide the settings" : "Show the settings", icon: SlidersIcon, run: toggle }]);
  const view: View = run === null ? chosen : info?.kind === "evaluate" ? "compare" : "tune";
  const show = (next: View) => (run === null ? choose(next) : navigate("control", [], { view: next, with: query.with }));
  const views: Record<View, () => { content: ReactNode; action: ReactNode }> = {
    stability: () => ({ content: <StabilityView setup={setup} drawn={drawn} />, action: <FlyWith design={design} /> }),
    try: () => ({ content: <TrialView schema={schemas.mission} drawn={drawn} />, action: <FlyWith design={design} /> }),
    tune: () => ({ content: <TuneSetup schema={schemas.tune} design={design} />, action: <StartTuning schema={schemas.tune} design={design} /> }),
    compare: () => ({ content: <CompareSetup schema={schemas.evaluate} mission={schemas.mission} design={design} />, action: <StartComparison schema={schemas.evaluate} mission={schemas.mission} design={design} /> }),
  };
  const { content, action } = views[view]();
  const jobAction = info?.kind === "tune" ? <TakeOver run={info} /> : info?.kind === "evaluate" ? <UseContender run={info} /> : null;
  return (
    <Page
      title="Control"
      detail={vehicle.name}
      actions={
        <>
          <IconButton icon={SlidersIcon} label={shown ? "Hide the settings" : "Show the settings"} active={shown} onClick={toggle} />
          {run === null ? action : jobAction}
        </>
      }
    >
      <SplitPane id="control.design" size={narrow ? 292 : 320} min={272} max={480} collapsed={!shown}>
        {[
          <DesignPane key="design" schema={schemas.mission} setup={setup} changes={changes} errors={refused} charts={run === null && (view === "stability" || view === "try")} />,
          <div key="main" className={styles.main}>
            <Tabs className={styles.tabs} label="What to do with the controller" tabs={TABS} active={view} onChange={show} />
            <TabPanel className={styles.view} label={TABS.find((t) => t.id === view)!.label}>
              {job ??
                (invalid ? (
                  <EmptyState icon={ErrorIcon} title="The design is not valid">
                    <a href={href("design")}>Correct it first</a>
                  </EmptyState>
                ) : (
                  content
                ))}
            </TabPanel>
          </div>,
        ]}
      </SplitPane>
    </Page>
  );
}
