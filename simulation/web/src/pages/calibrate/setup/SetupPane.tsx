import type { VehicleSpec } from "../../../api/specs";
import type { FieldError, JsonSchema, LogReading } from "../../../api/types";
import { compassPoint, sourceOf, topFor, weatherText } from "../../../domain/weather";
import { plural } from "../../../lib/format";
import { useVehicle } from "../../../state/vehicle";
import { Field, NumberField, TextField } from "../../../ui";
import { Launch } from "../../fly/setup/Launch";
import { isUnder, launchText, type Mission } from "../../fly/setup/mission";
import { Weather } from "../../fly/setup/Weather";
import styles from "../calibrate.module.css";
import { peaksOf } from "../log/signals";
import { changeSettings, type LogSettings } from "../page";
import type { Situation } from "../unknowns";
import { LogPart } from "./LogPart";
import { Part } from "./Part";
import { motorsText, RocketPart } from "./RocketPart";
import type { Day } from "./setup";
import { UnknownsPart } from "./UnknownsPart";

interface SetupPaneProps {
  /** Of a calibration. */
  schema: JsonSchema;
  vehicle: VehicleSpec;
  log: string;
  /** Null while it is loading. */
  reading: LogReading | null;
  settings: LogSettings;
  day: Day;
  /** The day as it was before anybody has set it. */
  usualDay: Day;
  /** Null as long as the log is not understood. */
  situation: Situation | null;
  parameters: readonly string[];
  errors: readonly FieldError[];
  suggestion: string;
}

const SECONDS = { unit: "s" };

/** Everything about a calibration: the log, the rocket and the day, and what to find out. */
export function SetupPane({ schema, vehicle, log, reading, settings, day, usualDay, situation, parameters, errors, suggestion }: SetupPaneProps) {
  const analysis = useVehicle((s) => s.analysis);
  const change = (changes: Partial<LogSettings>) => changeSettings(log, changes);
  const under = (...roots: string[]) => errors.filter((e) => roots.some((root) => isUnder(e.path, root)));
  const { environment, launch } = day;
  const height = (reading && !reading.problem && peaksOf(reading).height) || 100;
  return (
    <div>
      <Part id="log" title="Log" summary={log} errors={under("log", "columns", "scales", "time_offset")}>
        <LogPart log={log} reading={reading} settings={settings} />
      </Part>
      <Part id="unknowns" title="What to find out" summary={plural(parameters.length, "parameter")} errors={under("parameters")}>
        {situation ? <UnknownsPart situation={situation} chosen={settings.parameters} onChange={(next) => change({ parameters: next })} /> : <p className={styles.hint}>What a log can tell depends on what is in it.</p>}
      </Part>
      <Part id="rocket" title="Rocket" summary={[vehicle.name, motorsText(analysis)].filter(Boolean).join(", ")} errors={under("vehicle")}>
        <RocketPart vehicle={vehicle} analysis={analysis} />
      </Part>
      <Part id="weather" title="Weather of that day" summary={weatherText(environment)} errors={under("environment")}>
        <div className={styles.fields}>
          <p className={styles.hint}>As far as anybody knows. {sourceOf(environment) === "hand" ? "3 m/s of other wind either way are allowed for." : "1.5 m/s of other wind either way are allowed for."}</p>
          <Weather schema={schema} value={environment} usual={usualDay.environment} errors={errors} top={topFor(height)} onChange={(next) => change({ environment: next })} steady />
        </div>
      </Part>
      <Part id="launch" title="Launch" summary={launchText({ launch } as Mission, compassPoint)} errors={under("launch")}>
        <Launch schema={schema} value={launch} usual={usualDay.launch} errors={errors} windFrom={sourceOf(environment) === "hand" && environment.wind.model !== "none" ? environment.wind.from_deg : null} onChange={(next) => change({ launch: next })} />
      </Part>
      <Part id="fit" title="Fit" summary={settings.until === null ? "" : `the first ${settings.until} s`} errors={under("window", "prior_strength", "name")} defaultOpen={false}>
        <div className={styles.fields}>
          <Field label="Only the first" help="Then the rest of the flight is a test: does the calibrated simulation foretell it? Empty for all of it.">
            {(id) => <NumberField id={id} nullable value={settings.until} meta={SECONDS} min={0.5} placeholder="all" onChange={(until) => change({ until })} />}
          </Field>
          <Field label="Weight of what is usual" help="1 trusts the usual spreads as they are. Less lets the log speak alone, even where it says little.">
            {(id) => <NumberField id={id} value={settings.strength} min={0} onChange={(strength) => strength !== null && change({ strength })} />}
          </Field>
          <Field label="Name">{(id) => <TextField id={id} value={settings.name} placeholder={suggestion} onChange={(name) => change({ name })} />}</Field>
        </div>
      </Part>
    </div>
  );
}
