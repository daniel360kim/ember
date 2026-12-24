import { useState } from "react";
import type { EnvironmentSpec } from "../../../api/specs";
import { CONTROL_CHOICES } from "../../../domain/controllers";
import { parameterGroup, parametersByGroup } from "../../../domain/parameters";
import { DispersionControl, SchemaForm, type WidgetProps, type Widgets } from "../../../form";
import { plural } from "../../../lib/format";
import { useParameters } from "../../../state/catalog";
import { Button, Dialog, Field, NumberField } from "../../../ui";
import styles from "../train.module.css";
import type { PartOfSetup } from "./Task";
import type { TrainingSetup } from "./training";

const WIND_LEAD = ["model", "speed"];
const WIND_OMIT = ["from_deg", "reference_height", "exponent", "roughness_length", "gradient_height"];
const TURBULENCE_OMIT = ["model", "sigma", "seed"];
const LABELS = { "Wind.model": "Wind", "Wind.speed": "Speed", "Turbulence.intensity": "Turbulence", "EstimatorSpec.type": "Attitude from", "EstimatorSpec.rate": "Filter rate" };
const CHOICES = {
  "Wind.model": [
    { value: "none", label: "Still air" }, { value: "constant", label: "Uniform", hint: "the same at every height" }, { value: "power_law", label: "Sheared", hint: "grows with height" }, { value: "log", label: "Sheared, log law" },
  ],
  ...CONTROL_CHOICES,
};

const PERCENT = { unit: "", display_unit: "%", display_scale: 100 };
const ShareControl = ({ value, onChange, id, invalid }: WidgetProps<number>) => <NumberField id={id} value={value} meta={PERCENT} min={0} max={1} digits={3} invalid={invalid} onChange={(v) => v !== null && onChange(v)} />;
const WIDGETS: Widgets = { "Turbulence.intensity": { component: ShareControl } };

/** What differs from rocket to rocket, so that the policy does not learn one rocket by heart: parameters, air, and how well it knows its attitude. */
export function Spread({ schema, training, usual, errors, onChange }: PartOfSetup) {
  const { data: parameters } = useParameters();
  const [editing, setEditing] = useState(false);
  const { randomization, environment, estimator } = training;
  const varied = randomization.enabled ? Object.keys(randomization.parameters) : [];
  const groups = parametersByGroup((parameters ?? []).filter((p) => varied.includes(p.name)));
  const { wind, turbulence } = environment;
  const change = (next: Partial<EnvironmentSpec>) => onChange({ ...training, environment: { ...environment, ...next } });
  return (
    <div className={styles.fields}>
      <div className={styles.varied}>
        <div>
          <p>{varied.length === 0 ? "Nothing varies" : `${plural(varied.length, "parameter")} vary`}</p>
          <p className={styles.hint}>{varied.length === 0 ? "It would learn to fly one perfect rocket." : groups.map(([group, members]) => `${parameterGroup(group)} ${members.length}`).join(", ")}</p>
        </div>
        <Button size="sm" onClick={() => setEditing(true)}>
          Edit
        </Button>
      </div>
      {varied.length > 0 && (
        <Field label="Iterations until the full spread" help="It starts with perfect rockets and grows evenly. 0 begins with the full spread.">
          {(id) => <NumberField id={id} value={training.randomization_ramp} min={0} integer onChange={(n) => n !== null && onChange({ ...training, randomization_ramp: n })} />}
        </Field>
      )}
      {wind.model !== "profile" && <SchemaForm schema={schema} model="Wind" at="environment.wind" value={wind} defaults={usual.environment.wind} errors={errors} lead={WIND_LEAD} omit={wind.model === "none" ? [...WIND_OMIT, "speed"] : WIND_OMIT} labels={LABELS} choices={CHOICES} onChange={(next) => change({ wind: next })} />}
      <SchemaForm
        schema={schema} model="Turbulence" at="environment.turbulence" value={inEffect(turbulence)} defaults={inEffect(usual.environment.turbulence)} errors={errors} omit={TURBULENCE_OMIT} labels={LABELS} widgets={WIDGETS}
        onChange={(next) => change({ turbulence: { ...next, model: next.intensity === 0 ? "none" : next.model === "none" ? "dryden" : next.model } })}
      />
      <SchemaForm schema={schema} model="EstimatorSpec" at="estimator" value={estimator} defaults={usual.estimator} errors={errors} omit={estimator.type === "truth" || estimator.type === "noisy" ? RATE : NONE} labels={LABELS} choices={CHOICES} onChange={(next) => onChange({ ...training, estimator: next })} />
      {editing && <Parameters schema={schema} training={training} errors={errors} onChange={onChange} onClose={() => setEditing(false)} />}
    </div>
  );
}

const RATE = ["rate"];
const NONE: string[] = [];

/** Turbulence that is switched off has no strength, whatever the document says. */
const inEffect = (turbulence: EnvironmentSpec["turbulence"]): EnvironmentSpec["turbulence"] => (turbulence.model === "none" ? { ...turbulence, intensity: 0 } : turbulence);

/** Groups of episode parameters that a climb under power depends on. */
const GROUPS = ["motor", "gimbal", "mass", "aero", "air", "launch", "sensor"];
const RelevantDispersions = (props: WidgetProps<TrainingSetup["randomization"]["parameters"] | null>) => <DispersionControl {...props} expanded groups={GROUPS} />;
const SPREAD_WIDGETS: Widgets = { "DispersionSpec.parameters": { component: RelevantDispersions, block: "bare" } };
const ENABLED = ["enabled"];

function Parameters({ schema, training, errors, onChange, onClose }: Omit<PartOfSetup, "usual"> & { onClose: () => void }) {
  return (
    <Dialog title="What varies between the rockets" width={600} onClose={onClose} footer={<Button onClick={onClose}>Done</Button>}>
      <p className={styles.hint}>Every flight draws each ticked parameter at random between its limits, on its own. Factors multiply, the others add. A policy only copes with what it has met here.</p>
      <SchemaForm schema={schema} model="DispersionSpec" at="randomization" value={training.randomization} errors={errors} omit={ENABLED} widgets={SPREAD_WIDGETS} onChange={(randomization) => onChange({ ...training, randomization: { ...randomization, enabled: true } })} />
    </Dialog>
  );
}
