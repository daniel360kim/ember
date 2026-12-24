import { useState } from "react";
import { api } from "../../../api/client";
import type { EnvironmentSpec } from "../../../api/specs";
import type { FieldError, ImportedWeather, JsonSchema } from "../../../api/types";
import { byHand, groundMismatch, siteWith, sourceOf, withWeather, type WeatherSource } from "../../../domain/weather";
import { SchemaForm, type WidgetProps, type Widgets } from "../../../form";
import { Block } from "../../../form/Block";
import { sentence } from "../../../lib/format";
import { Button, Field, FileDrop, Notice, NumberField, Segmented, TextField, toast } from "../../../ui";
import styles from "../fly.module.css";
import { FromControl } from "./Compass";
import { isUnder } from "./mission";
import { useProfile } from "./profile";
import { ProfileChart } from "./ProfileChart";

interface WeatherProps {
  schema: JsonSchema;
  value: EnvironmentSpec;
  /** What the setup started from. */
  usual: EnvironmentSpec;
  errors: readonly FieldError[];
  onChange: (environment: EnvironmentSpec) => void;
  /** Height the rocket gets to, about, m. */
  top: number;
  /** Leaves out gusts and turbulence: nobody knows those of a day that is over. */
  steady?: boolean;
}

const SOURCES = [
  { value: "hand", label: "By hand" },
  { value: "forecast", label: "Forecast" },
  { value: "sounding", label: "Sounding" },
] as const;

/** Air and wind: set by hand, forecast for a place and time, or measured by a balloon. */
export function Weather({ schema, value, usual, errors, onChange, top, steady = false }: WeatherProps) {
  const used = sourceOf(value);
  // Another tab may be open while there is nothing to fly with in it yet.
  const [visit, setVisit] = useState<{ tab: WeatherSource; used: WeatherSource } | null>(null);
  const tab = visit?.used === used ? visit.tab : used;
  const show = (next: WeatherSource) => {
    const imported = { ...value.atmosphere, model: "profile" as const };
    const matching = value.atmosphere.profile.length > 1 && sourceOf({ ...value, atmosphere: imported }) === next;
    if (next === "hand") onChange(byHand(value));
    else if (matching) onChange(withWeather(value, imported));
    setVisit({ tab: next, used });
  };
  const take = (found: ImportedWeather) => {
    onChange(withWeather(value, found.atmosphere));
    if (found.notes.length > 0) toast.info("The weather was loaded, with some gaps filled", { detail: found.notes.map(sentence).join("\n") });
  };
  // Mistakes in what is left out below have their own places.
  const rest = errors.filter((e) => !REST_OMIT.some((name) => isUnder(e.path, `environment.${name}`)));
  /** A new gust starts where the rocket will meet it, in the direction of the wind. */
  const placed = (gust: EnvironmentSpec["gusts"][number], i: number) => (i >= value.gusts.length && gust.altitude === null ? { ...gust, altitude: Number((top / 3).toPrecision(1)), from_deg: value.wind.from_deg } : gust);
  const part = <K extends keyof EnvironmentSpec>(key: K) => ({ schema, at: `environment.${key}`, value: value[key], defaults: usual[key], errors, onChange: (next: EnvironmentSpec[K]) => onChange({ ...value, [key]: next }) });
  return (
    <div className={styles.fields}>
      <Segmented label="Where the weather comes from" size="sm" className={styles.wide} options={SOURCES} value={tab} onChange={show} />
      {tab === "hand" && <SchemaForm {...part("wind")} model="Wind" lead={WIND_LEAD} omit={WIND_OMIT[value.wind.model]} labels={LABELS} choices={CHOICES} widgets={WIDGETS} />}
      {tab === "forecast" && <Forecast value={value} onChange={onChange} onLoaded={take} />}
      {tab === "sounding" && <Sounding value={value} onLoaded={take} />}
      {tab !== "hand" && (used === tab ? <Imported value={value} onChange={onChange} /> : <p className={styles.hint}>Nothing is loaded yet. The flight still uses {used === "hand" ? "the weather set by hand" : `the ${used}`}.</p>)}
      {!steady && <SchemaForm schema={schema} model="Turbulence" at="environment.turbulence" value={inEffect(value.turbulence)} defaults={inEffect(usual.turbulence)} errors={errors} omit={TURBULENCE_OMIT} labels={LABELS} widgets={WIDGETS} onChange={(turbulence) => onChange({ ...value, turbulence: switched(turbulence) })} />}
      <Chart environment={value} top={top} />
      <Block title="Details" quiet defaultOpen={false}>
        {tab === "hand" && value.wind.model !== "none" && value.wind.model !== "constant" && <SchemaForm {...part("wind")} model="Wind" omit={SHEAR_OMIT[value.wind.model]} labels={LABELS} />}
        <SchemaForm schema={schema} value={value} defaults={usual} model="EnvironmentSpec" at="environment" errors={rest} omit={steady ? STEADY_OMIT : REST_OMIT} labels={LABELS} onChange={(next) => onChange({ ...next, gusts: next.gusts.map(placed) })} />
        {tab === "hand" && <SchemaForm {...part("atmosphere")} model="Atmosphere" omit={value.atmosphere.model === "offset" ? AIR_OMIT : [...AIR_OMIT, ...MEASURED]} labels={LABELS} choices={CHOICES} widgets={WIDGETS} />}
      </Block>
      <Block title="Site" quiet meta={value.site.name} defaultOpen={false}>
        <SchemaForm {...part("site")} model="Site" labels={LABELS} />
      </Block>
    </div>
  );
}

// --- fields -----------------------------------------------------------------------------------------

const WIND_LEAD = ["model", "speed", "from_deg"];
const SHEAR = ["reference_height", "exponent", "roughness_length", "gradient_height"];
const WIND_OMIT: Record<EnvironmentSpec["wind"]["model"], string[]> = { none: ["speed", "from_deg", ...SHEAR], constant: SHEAR, power_law: SHEAR, log: SHEAR, profile: ["speed", "from_deg", ...SHEAR] };
const SHEAR_OMIT = { power_law: [...WIND_LEAD, "roughness_length"], log: [...WIND_LEAD, "exponent"], profile: [...WIND_LEAD, ...SHEAR] };
const TURBULENCE_OMIT = ["model", "sigma", "seed"];
const REST_OMIT = ["site", "datetime", "atmosphere", "wind", "turbulence"];
const STEADY_OMIT = [...REST_OMIT, "gusts"];
const MEASURED = ["ground_temperature", "ground_pressure", "relative_humidity"];
const AIR_OMIT = ["profile", "source"];

const LABELS = {
  "Wind.model": "Wind", "Wind.from_deg": "From", "Wind.reference_height": "Measured at", "Wind.exponent": "Shear exponent", "Wind.gradient_height": "Grows up to", "Turbulence.intensity": "Turbulence",
  "Atmosphere.model": "Air", "Atmosphere.ground_temperature": "Temperature", "Atmosphere.ground_pressure": "Pressure", "Atmosphere.relative_humidity": "Humidity", "Site.name": "Name",
  "EnvironmentSpec.gusts": "Gusts", "Gust.altitude": "Height", "Gust.thickness": "Depth", "Gust.from_deg": "From",
};

const CHOICES = {
  "Wind.model": [
    { value: "none", label: "Still air" }, { value: "constant", label: "Uniform", hint: "the same at every height" }, { value: "power_law", label: "Sheared", hint: "grows with height" }, { value: "log", label: "Sheared, log law" },
  ],
  "Atmosphere.model": [{ value: "standard", label: "Standard" }, { value: "offset", label: "Measured at the site" }],
};

const PERCENT = { unit: "", display_unit: "%", display_scale: 100 };
const HECTOPASCAL = { unit: "Pa", display_unit: "hPa", display_scale: 0.01 };
const CELSIUS = { unit: "°C" };
const ZERO = 273.15;

const ShareControl = ({ value, onChange, id, invalid }: WidgetProps<number>) => <NumberField id={id} value={value} meta={PERCENT} min={0} max={1} digits={3} invalid={invalid} onChange={(v) => v !== null && onChange(v)} />;

const PressureControl = ({ value, onChange, id, invalid }: WidgetProps<number | null>) => <NumberField id={id} nullable value={value} meta={HECTOPASCAL} min={1} placeholder="standard" invalid={invalid} onChange={onChange} />;

const TemperatureControl = ({ value, onChange, id, invalid }: WidgetProps<number | null>) => (
  <NumberField id={id} nullable value={value === null ? null : Number((value - ZERO).toFixed(2))} meta={CELSIUS} min={-ZERO} placeholder="standard" invalid={invalid} onChange={(v) => onChange(v === null ? null : v + ZERO)} />
);

const WIDGETS: Widgets = {
  "Wind.from_deg": { component: FromControl }, "Turbulence.intensity": { component: ShareControl }, "Atmosphere.relative_humidity": { component: ShareControl },
  "Atmosphere.ground_pressure": { component: PressureControl }, "Atmosphere.ground_temperature": { component: TemperatureControl },
};

/** Turbulence that is switched off has no strength, whatever the document says. */
const inEffect = (turbulence: EnvironmentSpec["turbulence"]): EnvironmentSpec["turbulence"] => (turbulence.model === "none" ? { ...turbulence, intensity: 0 } : turbulence);

/** It is there as soon as it has a strength. */
function switched(turbulence: EnvironmentSpec["turbulence"]): EnvironmentSpec["turbulence"] {
  if (turbulence.intensity === 0) return { ...turbulence, model: "none" };
  return turbulence.model === "none" ? { ...turbulence, model: "dryden" } : turbulence;
}

// --- imported weather ----------------------------------------------------------------------------------

/** In a number field for a coordinate, more digits than usual matter. */
const PLACE = { unit: "deg" };

function Forecast({ value, onChange, onLoaded }: { value: EnvironmentSpec; onChange: WeatherProps["onChange"]; onLoaded: (found: ImportedWeather) => void }) {
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const { site } = value;
  const time = value.datetime?.slice(0, 16) ?? "";
  const load = async () => {
    setBusy(true);
    setProblem(null);
    try {
      onLoaded(await api.environment.weather({ latitude: site.latitude_deg, longitude: site.longitude_deg, time: value.datetime! }));
    } catch (error) {
      setProblem(sentence((error as Error).message));
    }
    setBusy(false);
  };
  const place = (key: "latitude_deg" | "longitude_deg", limit: number) => (id: string) => (
    <NumberField id={id} size="sm" value={site[key]} meta={PLACE} min={-limit} max={limit} digits={7} onChange={(v) => v !== null && onChange({ ...value, site: siteWith(site, { [key]: v }) })} />
  );
  return (
    <div className={styles.forecast}>
      <Field label="Latitude, north">{place("latitude_deg", 90)}</Field>
      <Field label="Longitude, east">{place("longitude_deg", 180)}</Field>
      <div className={styles.when}>
        <Field label="Local date and time">{(id) => <TextField id={id} size="sm" type="datetime-local" value={time} onChange={(text) => onChange({ ...value, datetime: text || null })} />}</Field>
        <Button size="sm" busy={busy} disabled={!time} onClick={() => void load()}>
          Get forecast
        </Button>
      </div>
      {problem && (
        <div className={styles.across}>
          <Notice tone="danger">{problem}</Notice>
        </div>
      )}
    </div>
  );
}

const SOUNDINGS = [".csv", ".txt", ".html", ".nc"];

function Sounding({ value, onLoaded }: { value: EnvironmentSpec; onLoaded: (found: ImportedWeather) => void }) {
  const [busy, setBusy] = useState(false);
  const read = async (file: File) => {
    setBusy(true);
    try {
      const { latitude_deg: latitude, longitude_deg: longitude } = value.site;
      onLoaded(await api.environment.sounding(file, { latitude: String(latitude), longitude: String(longitude), time: value.datetime ?? undefined }));
    } catch (error) {
      toast.error(`${file.name} could not be read`, error);
    }
    setBusy(false);
  };
  return <FileDrop label="Drop a sounding here" hint="CSV, University of Wyoming text, or NetCDF" accept={SOUNDINGS} busy={busy} onFiles={([file]) => void read(file!)} />;
}

/** What was imported, and whether it fits the site. */
function Imported({ value, onChange }: { value: EnvironmentSpec; onChange: WeatherProps["onChange"] }) {
  const { profile, source } = value.atmosphere;
  const ground = groundMismatch(value);
  return (
    <>
      <p className={styles.hint}>
        {source}. {profile.length} levels up to {Math.round((profile.at(-1)?.altitude ?? 0) / 100) / 10} km.
      </p>
      {ground !== null && (
        <Notice tone="warn" actions={<Button size="sm" onClick={() => onChange({ ...value, site: siteWith(value.site, { elevation: ground }) })}>Move the site</Button>}>
          The ground lies at {ground} m in this data, and at {value.site.elevation} m in the site.
        </Notice>
      )}
    </>
  );
}

/** The profile that results from all of the above. */
function Chart({ environment, top }: { environment: EnvironmentSpec; top: number }) {
  const { data, error } = useProfile(environment);
  if (error) return <p className={styles.wrong}>{sentence(error.message)}</p>;
  return data ? <ProfileChart profile={data} top={top} /> : <div className={styles.profile} />;
}
