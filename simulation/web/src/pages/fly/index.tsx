import { useMemo, useState, type ReactNode } from "react";
import { ApiError, api } from "../../api/client";
import type { VehicleSpec } from "../../api/specs";
import type { FieldError, JsonSchema } from "../../api/types";
import { href, leaving, navigate, useRoute } from "../../app/router";
import { changesBetween, changesText, type Change } from "../../domain/changes";
import { NoVehicle } from "../../domain/NoVehicle";
import { plural } from "../../lib/format";
import { useMeta, useSchemas } from "../../state/catalog";
import { useRuns } from "../../state/runs";
import { useVehicle, useVehicleMesh } from "../../state/vehicle";
import { Button, EmptyState, ErrorIcon, FlyIcon, IconButton, Notice, Page, SlidersIcon, SplitPane, TabPanel, Tabs, tip, toast, useCommands } from "../../ui";
import { hasPage } from "../registry";
import { isBatch, refText, untilFlown, type FlightRef } from "./data";
import { FlightList } from "./FlightList";
import styles from "./fly.module.css";
import { setMission, usePage, useSetup, type Setup } from "./page";
import { RunView } from "./RunView";
import { LaunchPreview } from "./setup/LaunchPreview";
import { forVehicle, problemsOf, suggestedName } from "./setup/mission";
import { usePreview, type Preview } from "./setup/preview";
import { PreviewLine } from "./setup/PreviewLine";
import { SetupPane } from "./setup/SetupPane";

/** Sets up a flight, flies it, and shows what happened. */
export default function FlyPage() {
  const { args, query } = useRoute();
  const [run] = args;
  const n = query.flight === undefined ? null : Number(query.flight);
  const vehicle = useVehicle((s) => s.draft);
  const { data: schemas, error } = useSchemas();
  const setup = useSetup();
  if (!vehicle && !run) {
    return (
      <Page title="Fly">
        <NoVehicle>This page flies a vehicle through the weather of your choice and shows what happens.</NoVehicle>
      </Page>
    );
  }
  if (error) {
    return (
      <Page title="Fly">
        <EmptyState icon={ErrorIcon} title="The settings could not be loaded">{error.message}</EmptyState>
      </Page>
    );
  }
  const main = run ? <RunView id={run} n={n} /> : null;
  const open = run ? { run, n } : null;
  return vehicle && setup && schemas ? <Cockpit vehicle={vehicle} setup={setup} schema={schemas.mission} open={open} main={main} /> : <Page title="Fly">{main}</Page>;
}

/** The open vehicle before a flight with these settings. */
function OnThePad({ vehicle, setup, preview }: { vehicle: VehicleSpec; setup: Setup; preview: Preview }) {
  const id = useVehicle((s) => s.id);
  const analysis = useVehicle((s) => s.analysis);
  const { mesh, error } = useVehicleMesh();
  if (error && !mesh) return <EmptyState title="The shape could not be drawn">{error}</EmptyState>;
  return <LaunchPreview id={id ?? ""} vehicle={vehicle} mesh={mesh} analysis={analysis} mission={setup.mission} flight={preview.flight} />;
}

interface CockpitProps {
  vehicle: VehicleSpec;
  setup: Setup;
  schema: JsonSchema;
  /** The run on screen, and which flight of it. */
  open: { run: string; n: number | null } | null;
  /** What shows it. */
  main: ReactNode;
}

function Cockpit({ vehicle, setup, schema, open, main }: CockpitProps) {
  const { pane, paneShown, refused } = usePage();
  const { data: meta } = useMeta();
  const runs = useRuns("flight");
  const narrow = innerWidth < 1180;
  const shown = paneShown ?? !(narrow && open !== null);
  const changes = useMemo(() => changesBetween(schema, setup.origin.mission, setup.mission), [schema, setup]);
  const suggestion = nameOf(setup, changes, vehicle);
  const problems = problemsOf(setup.mission, vehicle, meta?.tools ?? {});
  const errors = useMemo(() => [...problems, ...refused], [JSON.stringify(problems), refused]);
  const obstacle = useObstacle(vehicle);
  const ready = obstacle === null && problems.length === 0;
  const preview = usePreview(setup.mission, vehicle, ready);
  // A batch of its own is looked at as a whole; there is nothing to lay another flight over.
  const batch = open !== null && open.n === null && runs.some((r) => r.id === open.run && isBatch(r));
  const single = open && !batch ? { run: open.run, n: open.n ?? 0 } : null;
  const fly = useFly(setup, vehicle, suggestion, single, obstacle ?? problems[0]?.message ?? null);
  const toggle = () => usePage.setState({ paneShown: !shown });
  useCommands([{ id: "fly.setup", section: "Fly", title: shown ? "Hide the setup" : "Show the setup", icon: SlidersIcon, run: toggle }]);
  return (
    <Page
      title="Fly"
      detail={vehicle.name}
      actions={
        <>
          <IconButton icon={SlidersIcon} label={shown ? "Hide the setup" : "Show the setup"} active={shown} onClick={toggle} />
          <span {...tip(fly.reason ?? `Fly ${vehicle.name}${setup.mission.flights > 1 ? ` ${setup.mission.flights} times` : ""}`, { keys: fly.reason ? undefined : "mod+enter" })}>
            <Button variant="primary" icon={FlyIcon} busy={fly.busy} disabled={fly.reason !== null} onClick={fly.run}>
              {setup.mission.flights > 1 ? `Fly ${plural(setup.mission.flights, "flight")}` : "Fly"}
            </Button>
          </span>
        </>
      }
    >
      <SplitPane id="fly.setup" size={narrow ? 312 : 336} min={288} max={520} collapsed={!shown}>
        {[
          <div key="pane" className={styles.pane}>
            <Tabs className={styles.paneTabs} label="Setup and flights" tabs={[{ id: "setup", label: "Setup" }, { id: "flights", label: "Flights", count: runs.length || undefined }]} active={pane} onChange={(next) => usePage.setState({ pane: next })} />
            <TabPanel label={pane === "setup" ? "Setup" : "Flights"} className={styles.paneBody}>
              {pane === "setup" ? (
                <>
                  {obstacle && (
                    <Notice tone="danger">
                      {obstacle}. {hasPage("design") && <a href={href("design")}>Open the design</a>}
                    </Notice>
                  )}
                  <SetupPane schema={schema} setup={setup} changes={changes} errors={errors} suggestion={suggestion} />
                </>
              ) : (
                <FlightList open={single} run={open?.run ?? null} />
              )}
            </TabPanel>
            {pane === "setup" && ready && <PreviewLine preview={preview} mission={setup.mission} />}
          </div>,
          <div key="main" className={styles.main}>
            {main ?? <OnThePad vehicle={vehicle} setup={setup} preview={preview} />}
          </div>,
        ]}
      </SplitPane>
    </Page>
  );
}

/** What a run is called when nobody gives it a name: the file it came from and what was changed, or what is flown. */
function nameOf({ mission, origin }: Setup, changes: readonly Change[], vehicle: VehicleSpec): string {
  if (origin.preset === null) return suggestedName(mission, vehicle);
  return changes.length === 0 ? origin.name : `${origin.name}, ${changesText(changes, 2)}`;
}

/** Why the vehicle itself cannot fly. */
function useObstacle(vehicle: VehicleSpec): string | null {
  const invalid = useVehicle((s) => s.errors.length > 0);
  if (invalid) return "The design is not valid";
  return vehicle.stages.every((stage) => stage.motors.length === 0) ? "The vehicle has no motor" : null;
}

/** Starts the flight and goes to where it can be watched, unless the user has gone elsewhere meanwhile. `open`: the flight on screen until then. `reason`: why it cannot start. */
function useFly(setup: Setup, vehicle: VehicleSpec, suggestion: string, open: FlightRef | null, reason: string | null) {
  const { query } = useRoute();
  const [busy, setBusy] = useState(false);
  const start = async () => {
    setBusy(true);
    const left = leaving();
    const { mission } = setup;
    const config = { ...forVehicle(mission, vehicle), name: mission.name.trim() || suggestion, vehicle };
    try {
      const { id } = await api.runs.create("flight", config);
      if (mission.name) setMission(setup, { ...mission, name: "" });
      usePage.setState((s) => ({ fresh: id, before: open ? { ...s.before, [id]: refText(open) } : s.before }));
      if (mission.flights === 1) await untilFlown(id, left);
      if (!left.aborted) navigate("fly", [id], { with: query.with });
    } catch (error) {
      const errors: FieldError[] = error instanceof ApiError ? error.errors : [];
      usePage.setState({ refused: errors });
      toast.error("The flight could not be started", error, config);
    }
    setBusy(false);
  };
  useCommands([{ id: "fly.start", section: "Fly", title: suggestion ? `Fly ${suggestion}` : "Fly", icon: FlyIcon, keys: "mod+enter", disabled: reason !== null || busy, run: () => void start() }]);
  return { busy, reason, run: () => void start() };
}
