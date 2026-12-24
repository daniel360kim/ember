import { useMemo, useState, type DragEvent, type ReactNode } from "react";
import { ApiError, api } from "../../api/client";
import type { VehicleSpec } from "../../api/specs";
import type { FieldError, JsonSchema, LogReading, ParameterInfo, RunInfo } from "../../api/types";
import { navigate, useRoute } from "../../app/router";
import { NoVehicle } from "../../domain/NoVehicle";
import { RunList } from "../../domain/RunList";
import { sentence } from "../../lib/format";
import { useParameters, useSchemas } from "../../state/catalog";
import { useRun, useRuns } from "../../state/runs";
import { useVehicle } from "../../state/vehicle";
import { Button, CalibrateIcon, EmptyState, ErrorIcon, IconButton, Page, SlidersIcon, SplitPane, TabPanel, Tabs, tip, toast, useCommands } from "../../ui";
import { useSetup as useFlight } from "../fly/page";
import styles from "./calibrate.module.css";
import { calibrationSummary, type CalibrationConfig } from "./calibration";
import { openLog, repeatCalibration, useLogs, useReading } from "./data";
import { LogView } from "./log/LogView";
import { OpenLog } from "./log/OpenLog";
import { FIRST_SETTINGS, settingsOf, usePage, type LogSettings } from "./page";
import { RunView } from "./result/RunView";
import { UseResult } from "./result/UseResult";
import { configOf, firstDay, problemOf, suggestedName, type Day } from "./setup/setup";
import { SetupPane } from "./setup/SetupPane";
import { kindOf, proposed, situationOf, unknownLabel, usable } from "./unknowns";
import { differenceText } from "./words";

/** What a recorded flight says about the rocket. */
export default function CalibratePage() {
  const [run] = useRoute().args;
  const vehicle = useVehicle((s) => s.draft);
  const { data: schemas, error } = useSchemas();
  const flight = useFlight();
  const result = run ? <RunView id={run} /> : null;
  if (!vehicle) return <Page title="Calibrate">{result ?? <NoVehicle>This page compares the log of a real flight with the simulation, and finds what about the rocket is different.</NoVehicle>}</Page>;
  if (error) {
    return (
      <Page title="Calibrate">
        <EmptyState icon={ErrorIcon} title="The settings could not be loaded">{error.message}</EmptyState>
      </Page>
    );
  }
  if (!schemas || !flight) return <Page title="Calibrate">{null}</Page>;
  return <Bench vehicle={vehicle} schema={schemas.calibrate} usualDay={firstDay(flight)} run={run ?? null} result={result} />;
}

interface BenchProps {
  vehicle: VehicleSpec;
  schema: JsonSchema;
  usualDay: Day;
  /** The calibration on screen, and its view. */
  run: string | null;
  result: ReactNode;
}

function Bench({ vehicle, schema, usualDay, run, result }: BenchProps) {
  const { pane, paneShown, refused, log: wanted, settings: kept } = usePage();
  const { data: logs } = useLogs();
  const { data: known } = useParameters();
  const runs = useRuns("calibrate");
  const { info, detail } = useRun(run);
  // The file may be gone since the last visit.
  const log = wanted !== null && (!logs || logs.some((l) => l.id === wanted)) ? wanted : null;
  const settings = log ? settingsOf(kept, log) : FIRST_SETTINGS;
  const { data: reading, error } = useReading(log, settings.how);
  const day = useMemo((): Day => ({ environment: settings.environment ?? usualDay.environment, launch: settings.launch ?? usualDay.launch }), [settings.environment, settings.launch, usualDay]);
  const situation = useMemo(() => (reading && !reading.problem ? situationOf(reading, vehicle) : null), [reading, vehicle]);
  const parameters = situation ? usable(settings.parameters ?? proposed(situation), situation) : [];
  const suggestion = log ? suggestedName(log) : "";
  const narrow = innerWidth < 1180;
  const shown = paneShown ?? !(narrow && run !== null);
  const toggle = () => usePage.setState({ paneShown: !shown });
  useCommands([{ id: "calibrate.pane", section: "Calibrate", title: shown ? "Hide the setup" : "Show the setup", icon: SlidersIcon, run: toggle }]);
  const main =
    result ??
    (log === null ? (
      <OpenLog vehicle={vehicle} day={day} />
    ) : reading ? (
      <LogView log={reading} settings={settings} vehicle={vehicle} />
    ) : (
      <EmptyState icon={error ? ErrorIcon : undefined} title={error ? `${log} cannot be read` : "Reading the log"}>
        {error && sentence(error.message)}
      </EmptyState>
    ));
  return (
    <Page
      title="Calibrate"
      detail={vehicle.name}
      actions={
        <>
          <IconButton icon={SlidersIcon} label={shown ? "Hide the setup" : "Show the setup"} active={shown} onClick={toggle} />
          {run && info?.kind === "calibrate" ? <UseResult run={info} /> : <Start vehicle={vehicle} log={reading} settings={settings} day={day} parameters={parameters} suggestion={suggestion} />}
        </>
      }
    >
      <div className={styles.page} onDragOver={(event) => isFile(event) && event.preventDefault()} onDrop={dropFile}>
        <SplitPane id="calibrate.setup" size={narrow ? 312 : 336} min={288} max={520} collapsed={!shown}>
          {[
            <div key="pane" className={styles.pane}>
              <Tabs className={styles.paneTabs} label="Setup and calibrations" tabs={[{ id: "setup", label: "Setup" }, { id: "runs", label: "Calibrations", count: runs.length || undefined }]} active={pane} onChange={(next) => usePage.setState({ pane: next })} />
              <TabPanel label={pane === "setup" ? "Setup" : "Calibrations"} className={styles.paneBody}>
                {pane === "runs" ? (
                  <RunList kind="calibrate" noun="calibration" empty="None yet. Every calibration is kept here, to look at again and to compare what several flights say." selected={run} main={run} result={(info) => resultText(info, known)} />
                ) : log ? (
                  <SetupPane schema={schema} vehicle={vehicle} log={log} reading={reading} settings={settings} day={day} usualDay={usualDay} situation={situation} parameters={parameters} errors={refused} suggestion={suggestion} />
                ) : detail && info?.kind === "calibrate" ? (
                  <div className={styles.nothing}>
                    <p>No log is open to set up another calibration with.</p>
                    <Button size="sm" onClick={() => repeatCalibration(detail.config as unknown as CalibrationConfig)}>
                      Set up another one like this
                    </Button>
                  </div>
                ) : (
                  <p className={styles.nothing}>Open a flight log first. Then the day of the flight and what to find out are set here.</p>
                )}
              </TabPanel>
            </div>,
            <div key="main" className={styles.main}>
              {main}
            </div>,
          ]}
        </SplitPane>
      </div>
    </Page>
  );
}

const isFile = (event: DragEvent): boolean => event.dataTransfer.types.includes("Files");

/** A log dropped anywhere on the page is opened. */
function dropFile(event: DragEvent): void {
  const [file] = event.dataTransfer.files;
  if (!file || event.defaultPrevented) return;
  event.preventDefault();
  void openLog(file);
}

/** "total impulse -4.7 %, drag +16 %" */
function resultText({ summary }: RunInfo, known: ParameterInfo[] | null): string {
  const found = calibrationSummary(summary);
  return found && known ? Object.entries(found.parameters).slice(0, 3).map(([name, { value }]) => `${unknownLabel(name).toLowerCase()} ${differenceText(kindOf(name, known), value)}`).join(", ") : "";
}

interface StartProps {
  vehicle: VehicleSpec;
  log: LogReading | null;
  settings: LogSettings;
  day: Day;
  parameters: string[];
  suggestion: string;
}

/** The button that starts a calibration, and goes to where it can be watched. */
function Start({ vehicle, log, settings, day, parameters, suggestion }: StartProps) {
  const invalid = useVehicle((s) => s.errors.length > 0);
  const [busy, setBusy] = useState(false);
  const reason = invalid ? "The design is not valid" : vehicle.stages.every((s) => s.motors.length === 0) ? "The vehicle has no motor" : problemOf(log, parameters);
  const start = async () => {
    const config = { ...configOf(log!, settings, day, parameters, suggestion), vehicle };
    setBusy(true);
    try {
      const { id } = await api.runs.create("calibrate", config);
      usePage.setState({ refused: [] });
      navigate("calibrate", [id]);
    } catch (error) {
      const errors: FieldError[] = error instanceof ApiError ? error.errors : [];
      usePage.setState({ refused: errors });
      toast.error("The calibration could not be started", error, config);
    }
    setBusy(false);
  };
  useCommands([{ id: "calibrate.start", section: "Calibrate", title: "Start the calibration", icon: CalibrateIcon, keys: "mod+enter", disabled: reason !== null || busy, run: () => void start() }]);
  return (
    <span {...tip(reason ?? "Find out what about the rocket is different", { keys: reason ? undefined : "mod+enter" })}>
      <Button variant="primary" icon={CalibrateIcon} busy={busy} disabled={reason !== null} onClick={() => void start()}>
        Calibrate
      </Button>
    </span>
  );
}
