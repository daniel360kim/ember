import { useMemo } from "react";
import type { FieldError, JsonSchema } from "../../../api/types";
import type { Change } from "../../../domain/changes";
import { isSteered } from "../../../domain/controllers";
import { compassPoint, sourceOf, topFor, weatherText } from "../../../domain/weather";
import { SchemaForm } from "../../../form";
import { Block } from "../../../form/Block";
import { useVehicle } from "../../../state/vehicle";
import styles from "../fly.module.css";
import { setMission, type Setup } from "../page";
import { Batch, batchText } from "./Batch";
import { Control, controlText } from "./Control";
import { Launch } from "./Launch";
import { isUnder, launchText, type Mission } from "./mission";
import { Part } from "./Part";
import { Presets } from "./Presets";
import { Weather } from "./Weather";

interface SetupPaneProps {
  schema: JsonSchema;
  setup: Setup;
  changes: readonly Change[];
  /** Mistakes in the mission, by path. */
  errors: readonly FieldError[];
  /** Name of the next run if nobody gives it one. */
  suggestion: string;
}

const NUMERICS_LEAD = ["stop", "t_max", "output_rate"];
const NUMERICS_LABELS = { stop: "Ends at", t_max: "Gives up after", output_rate: "Samples", rtol: "Relative tolerance", atol: "Absolute tolerance", dt_max: "Largest step", physics: "Physics" };

/** Everything about a flight except the vehicle. */
export function SetupPane({ schema, setup, changes, errors, suggestion }: SetupPaneProps) {
  const vehicle = useVehicle((s) => s.draft)!;
  const analysis = useVehicle((s) => s.analysis);
  const { mission, origin: { mission: usual } } = setup;
  const change = (next: Mission) => setMission(setup, next);
  const under = (...roots: string[]) => errors.filter((e) => roots.some((root) => isUnder(e.path, root)));
  const allButSeed = useMemo(() => Object.keys(schema.properties ?? {}).filter((name) => name !== "seed"), [schema]);
  return (
    <div>
      <Presets setup={setup} changes={changes} />
      <Part id="weather" title="Weather" summary={weatherText(mission.environment)} errors={under("environment")}>
        <Weather schema={schema} value={mission.environment} usual={usual.environment} errors={errors} top={topFor(roughApogee(analysis))} onChange={(environment) => change({ ...mission, environment })} />
      </Part>
      <Part id="launch" title="Launch" summary={launchText(mission, compassPoint)} errors={under("launch")}>
        <Launch schema={schema} value={mission.launch} usual={usual.launch} errors={errors} windFrom={sourceOf(mission.environment) === "hand" && mission.environment.wind.model !== "none" ? mission.environment.wind.from_deg : null} onChange={(launch) => change({ ...mission, launch })} />
      </Part>
      {isSteered(vehicle) && (
        <Part id="control" title="Control" summary={controlText(mission)} errors={under("controller", "estimator", "guidance")}>
          <Control schema={schema} mission={mission} usual={usual} errors={errors} steering={analysis?.steering ?? null} onChange={change} />
        </Part>
      )}
      <Part id="flights" title="Flights" summary={batchText(mission)} errors={under("flights", "dispersions", "name")}>
        <Batch schema={schema} mission={mission} errors={errors} suggestion={suggestion} onChange={change} />
      </Part>
      <Part id="numerics" title="Numerics" summary="" errors={under("simulation", "seed")} defaultOpen={false}>
        <div className={styles.fields}>
          <SchemaForm schema={schema} model="SimulationSpec" at="simulation" value={mission.simulation} defaults={usual.simulation} errors={errors} lead={NUMERICS_LEAD} labels={NUMERICS_LABELS} onChange={(simulation) => change({ ...mission, simulation })} />
          <Block title="Chance" quiet defaultOpen={false}>
            <SchemaForm schema={schema} value={mission} defaults={usual} errors={under("seed")} omit={allButSeed} onChange={change} />
          </Block>
        </div>
      </Part>
    </div>
  );
}

const G = 9.80665;

/** Height the vehicle would reach straight up, without much drag, m. Good enough to choose an axis. */
function roughApogee(analysis: { mass: { total: number }; motors: { count: number; impulse: number; burn_time: number }[] } | null): number {
  if (!analysis || analysis.motors.length === 0) return 100;
  const impulse = analysis.motors.reduce((sum, m) => sum + m.count * m.impulse, 0);
  const burn = Math.max(...analysis.motors.map((m) => m.burn_time));
  const speed = Math.max(0, impulse / analysis.mass.total - G * burn);
  return (speed * burn) / 2 + (0.6 * speed ** 2) / (2 * G);
}
