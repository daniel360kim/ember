import { useMemo, useState } from "react";
import { ApiError, api } from "../../api/client";
import type { VehicleSpec } from "../../api/specs";
import type { FieldError, JsonSchema, TrainingCheck } from "../../api/types";
import { href, navigate, useRoute } from "../../app/router";
import { changesBetween, changesText, type Change } from "../../domain/changes";
import { isSteered } from "../../domain/controllers";
import { NoVehicle } from "../../domain/NoVehicle";
import { sentence } from "../../lib/format";
import { useSchemas } from "../../state/catalog";
import { useRuns } from "../../state/runs";
import { useVehicle } from "../../state/vehicle";
import { Button, EmptyState, ErrorIcon, GimbalIcon, IconButton, Notice, Page, SlidersIcon, SplitPane, TabPanel, Tabs, tip, toast, TrainIcon, useCommands } from "../../ui";
import { hasPage } from "../registry";
import { useCheck } from "./data";
import { setTraining, usePage, useSetup, type Setup } from "./page";
import { RunView } from "./RunView";
import { Preview } from "./setup/Preview";
import { SetupPane } from "./setup/SetupPane";
import { adviceOn, problemsOf, suggestedName, type Advice } from "./setup/training";
import styles from "./train.module.css";
import { TrainingList } from "./TrainingList";

/** Sets up a training, watches it learn, and looks at what came out. */
export default function TrainPage() {
  const { args } = useRoute();
  const [run] = args;
  const vehicle = useVehicle((s) => s.draft);
  const { data: schemas, error } = useSchemas();
  const setup = useSetup();
  if (!vehicle && !run) {
    return (
      <Page title="Train">
        <NoVehicle>This page teaches a small neural network to hold a rocket upright with its nozzle.</NoVehicle>
      </Page>
    );
  }
  if (error) {
    return (
      <Page title="Train">
        <EmptyState icon={ErrorIcon} title="The settings could not be loaded">{error.message}</EmptyState>
      </Page>
    );
  }
  if (vehicle && setup && schemas) return <Gymnasium vehicle={vehicle} setup={setup} schema={schemas.training} run={run ?? null} />;
  return <Page title="Train">{run && <RunView key={run} id={run} />}</Page>;
}

interface GymnasiumProps {
  vehicle: VehicleSpec;
  setup: Setup;
  schema: JsonSchema;
  /** The run on screen. */
  run: string | null;
}

function Gymnasium({ vehicle, setup, schema, run }: GymnasiumProps) {
  const { pane, paneShown, refused } = usePage();
  const runs = useRuns("train");
  const narrow = innerWidth < 1180;
  // The crowd needs the room more than settings that were already used.
  const shown = paneShown ?? (run === null || innerWidth >= 1700);
  const obstacle = useObstacle(vehicle);
  const { training, origin } = setup;
  const changes = useMemo(() => changesBetween(schema, origin.training, training), [schema, setup]);
  const suggestion = nameOf(setup, changes, vehicle);
  const problems = problemsOf(training);
  const checked = useCheck(training, obstacle || problems.length > 0 ? null : vehicle);
  // The mistakes that the page finds itself have better words, and are there at once.
  const found = problems.length > 0 ? problems : checked.error instanceof ApiError ? checked.error.errors : NONE;
  const errors = useMemo(() => [...found, ...refused], [JSON.stringify(found), refused]);
  const problem = found[0]?.message ?? (checked.error ? checked.error.message : null);
  const start = useStart(setup, vehicle, suggestion, obstacle ?? problem);
  const toggle = () => usePage.setState({ paneShown: !shown });
  useCommands([{ id: "train.setup", section: "Train", title: shown ? "Hide setup and trainings" : "Show setup and trainings", icon: SlidersIcon, run: toggle }]);
  const check = found.length > 0 ? null : checked.data;
  const advice = adviceOn(training, check?.weights ?? null);
  return (
    <Page
      title="Train"
      detail={vehicle.name}
      actions={
        <>
          <IconButton icon={SlidersIcon} label={shown ? "Hide setup and trainings" : "Show setup and trainings"} active={shown} onClick={toggle} />
          <span {...tip(start.reason ? sentence(start.reason) : `Train ${suggestion}`, { keys: start.reason ? undefined : "mod+enter" })}>
            <Button variant="primary" icon={TrainIcon} busy={start.busy} disabled={start.reason !== null} onClick={start.run}>
              Train
            </Button>
          </span>
        </>
      }
    >
      <SplitPane id="train.setup" size={narrow ? 312 : 336} min={288} max={520} collapsed={!shown}>
        {[
          <div key="pane" className={styles.pane}>
            <Tabs className={styles.paneTabs} label="Setup and trainings" tabs={[{ id: "setup", label: "Setup" }, { id: "trainings", label: "Trainings", count: runs.length || undefined }]} active={pane} onChange={(next) => usePage.setState({ pane: next })} />
            <TabPanel label={pane === "setup" ? "Setup" : "Trainings"} className={styles.paneBody}>
              {pane === "setup" ? (
                <>
                  {obstacle && (
                    <Notice tone="danger">
                      {obstacle}. {hasPage("design") && <a href={href("design")}>Open the design</a>}
                    </Notice>
                  )}
                  <SetupPane schema={schema} setup={setup} changes={changes} errors={errors} suggestion={suggestion} check={check} advice={advice} />
                </>
              ) : (
                <TrainingList run={run} />
              )}
            </TabPanel>
          </div>,
          <div key="main" className={styles.main}>
            {run ? <RunView key={run} id={run} /> : <BeforeTraining vehicle={vehicle} setup={setup} schema={schema} check={check} problem={problem} advice={advice} />}
          </div>,
        ]}
      </SplitPane>
    </Page>
  );
}

const NONE: FieldError[] = [];

interface BeforeTrainingProps {
  vehicle: VehicleSpec;
  setup: Setup;
  schema: JsonSchema;
  check: TrainingCheck | null;
  problem: string | null;
  advice: Advice | null;
}

function BeforeTraining({ vehicle, setup, problem, ...facts }: BeforeTrainingProps) {
  if (!isSteered(vehicle)) {
    return (
      <EmptyState icon={GimbalIcon} title="Nothing steers the thrust" actions={hasPage("design") && <Button onClick={() => navigate("design", [], { view: "steering" })}>Add a gimbal</Button>}>
        {vehicle.name} has no motor on a gimbal, so there is nothing a policy could move.
      </EmptyState>
    );
  }
  return <Preview {...facts} vehicle={vehicle} training={setup.training} usual={setup.origin.training} onChange={(training) => setTraining(setup, training)} problem={problem && sentence(problem)} />;
}

/** What a run is called when nobody gives it a name: the file it came from and what was changed, or what is trained. */
function nameOf({ training, origin }: Setup, changes: readonly Change[], vehicle: VehicleSpec): string {
  if (origin.preset === null) return suggestedName(training, vehicle);
  return changes.length === 0 ? origin.name : `${origin.name}, ${changesText(changes, 2)}`;
}

/** Why the vehicle itself cannot be trained on. */
function useObstacle(vehicle: VehicleSpec): string | null {
  const invalid = useVehicle((s) => s.errors.length > 0);
  if (invalid) return "The design is not valid";
  return isSteered(vehicle) ? null : "The vehicle has no gimbal";
}

/** Starts the training and goes to where it can be watched. `reason`: why it cannot start. */
function useStart(setup: Setup, vehicle: VehicleSpec, suggestion: string, reason: string | null) {
  const { query } = useRoute();
  const [busy, setBusy] = useState(false);
  const start = async () => {
    setBusy(true);
    const { training } = setup;
    const config = { ...training, name: training.name.trim() || suggestion, vehicle };
    try {
      const { id } = await api.runs.create("train", config);
      if (training.name) setTraining(setup, { ...training, name: "" });
      navigate("train", [id], { with: query.with });
    } catch (error) {
      usePage.setState({ refused: error instanceof ApiError ? error.errors : [] });
      toast.error("The training could not be started", error, config);
    }
    setBusy(false);
  };
  useCommands([{ id: "train.start", section: "Train", title: `Train ${suggestion}`, icon: TrainIcon, keys: "mod+enter", disabled: reason !== null || busy, run: () => void start() }]);
  return { busy, reason, run: () => void start() };
}
