import type { EnvironmentSpec } from "../../../api/specs";
import { usualDispersions, useVehicleParameters } from "../../../domain/parameters";
import { SchemaForm, Spreads, type WidgetProps, type Widgets } from "../../../form";
import { NumberField } from "../../../ui";
import styles from "../train.module.css";
import { Fields } from "./Fields";
import type { PartOfSetup } from "./Task";

/** Groups of parameters that a flight under power depends on. */
const GROUPS = ["motor", "gimbal", "mass", "aero", "air", "launch", "sensor"];
const RAMP = ["randomization_ramp"];

const WIND_LEAD = ["model", "speed"];
const WIND_OMIT = ["from_deg", "reference_height", "exponent", "roughness_length", "gradient_height"];
const TURBULENCE_OMIT = ["model", "sigma", "seed"];
const RATE = ["rate"];
const NONE: string[] = [];

const LABELS = { randomization_ramp: "Full spread after", "Wind.model": "Wind", "Wind.speed": "Speed", "Turbulence.intensity": "Turbulence", "EstimatorSpec.type": "Sensors", "EstimatorSpec.rate": "Filter rate" };
const CHOICES = {
  "Wind.model": [
    { value: "none", label: "Still air" }, { value: "constant", label: "Uniform", hint: "the same at every height" }, { value: "power_law", label: "Sheared", hint: "grows with height" }, { value: "log", label: "Sheared, log law" },
  ],
  "EstimatorSpec.type": [
    { value: "truth", label: "Perfect" }, { value: "noisy", label: "Noisy gyro", hint: "and the true attitude" }, { value: "mahony", label: "Mahony filter", hint: "as on the flight computer" }, { value: "ekf", label: "Kalman filter" },
  ],
};

const PERCENT = { unit: "", display_unit: "%", display_scale: 100 };
const ITERATIONS = { unit: "iterations" };
const ShareControl = ({ value, onChange, id, invalid }: WidgetProps<number>) => <NumberField id={id} value={value} meta={PERCENT} min={0} max={1} digits={3} invalid={invalid} onChange={(v) => v !== null && onChange(v)} />;
const RampControl = ({ value, onChange, id, invalid }: WidgetProps<number>) => <NumberField id={id} value={value} meta={ITERATIONS} min={0} integer invalid={invalid} onChange={(v) => v !== null && onChange(v)} />;
const WIDGETS: Widgets = { "Turbulence.intensity": { component: ShareControl }, "TrainingSpec.randomization_ramp": { component: RampControl } };

/** Turbulence that is switched off has no strength, whatever the document says. */
const inEffect = (turbulence: EnvironmentSpec["turbulence"]): EnvironmentSpec["turbulence"] => (turbulence.model === "none" ? { ...turbulence, intensity: 0 } : turbulence);

/** What differs from rocket to rocket, so that the policy does not learn one of them by heart: parameters, air, and how well it knows its attitude. */
export function Spread(setup: PartOfSetup) {
  const { schema, training, usual, errors, onChange } = setup;
  const { randomization, environment, estimator } = training;
  const { wind, turbulence } = environment;
  const usualSpreads = usualDispersions(useVehicleParameters() ?? [], GROUPS);
  const varied = randomization && !randomization.enabled ? { ...randomization, parameters: {} } : randomization;
  const change = (next: Partial<EnvironmentSpec>) => onChange({ ...training, environment: { ...environment, ...next } });
  return (
    <div className={styles.fields}>
      <Spreads schema={schema} at="randomization" value={varied} usual={usualSpreads} errors={errors} groups={GROUPS} onChange={(next) => onChange({ ...training, randomization: next && { ...next, enabled: true } })}>
        Every flight draws each ticked parameter at random between its limits, on its own. A policy copes only with what it has met here.
      </Spreads>
      {Object.keys((varied ?? usualSpreads).parameters).length > 0 && <Fields {...setup} names={RAMP} labels={LABELS} widgets={WIDGETS} />}
      {wind.model !== "profile" && (
        <SchemaForm schema={schema} model="Wind" at="environment.wind" value={wind} defaults={usual.environment.wind} errors={errors} lead={WIND_LEAD} omit={wind.model === "none" ? [...WIND_OMIT, "speed"] : WIND_OMIT} labels={LABELS} choices={CHOICES} onChange={(next) => change({ wind: next })} />
      )}
      <SchemaForm
        schema={schema} model="Turbulence" at="environment.turbulence" value={inEffect(turbulence)} defaults={inEffect(usual.environment.turbulence)} errors={errors} omit={TURBULENCE_OMIT} labels={LABELS} widgets={WIDGETS}
        onChange={(next) => change({ turbulence: { ...next, model: next.intensity === 0 ? "none" : next.model === "none" ? "dryden" : next.model } })}
      />
      <SchemaForm schema={schema} model="EstimatorSpec" at="estimator" value={estimator} defaults={usual.estimator} errors={errors} omit={estimator.type === "mahony" || estimator.type === "ekf" ? NONE : RATE} labels={LABELS} choices={CHOICES} onChange={(next) => onChange({ ...training, estimator: next })} />
    </div>
  );
}
