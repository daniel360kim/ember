import { useMemo } from "react";
import type { Analysis, FieldError, JsonSchema } from "../../../api/types";
import { href } from "../../../app/router";
import { SchemaForm, type WidgetProps, type Widgets } from "../../../form";
import { Block } from "../../../form/Block";
import { switchVariant } from "../../../form/schema";
import { formatNumber } from "../../../lib/format";
import { Select } from "../../../ui";
import { hasPage } from "../../registry";
import styles from "../fly.module.css";
import { CONTROLLERS, type Mission } from "./mission";

interface ControlProps {
  schema: JsonSchema;
  mission: Mission;
  /** What the setup started from. */
  usual: Mission;
  errors: readonly FieldError[];
  onChange: (mission: Mission) => void;
  steering: Analysis["steering"];
}

type ControllerType = Mission["controller"]["type"];

const ABOUT: Record<ControllerType, string> = {
  none: "nozzle stays centred", pid: "as on the flight computer", lqr: "designed for the burn", indi: "from measured acceleration", mpc: "plans ahead", mppi: "tries out many plans", policy: "a trained network",
  firmware: "the C++ code itself",
};
const OPTIONS = (Object.keys(CONTROLLERS) as ControllerType[]).map((value) => ({ value, label: CONTROLLERS[value].name, hint: ABOUT[value] }));

/** Another type keeps the gains that both have. */
function TypeControl({ value, onChange, shape, id, invalid }: WidgetProps<Mission["controller"]>) {
  if (shape.kind !== "union") return null;
  const change = (type: ControllerType) => onChange(switchVariant(shape.variants.find((v) => v.id === type)!, value) as Mission["controller"]);
  return <Select id={id} options={OPTIONS} value={value.type} invalid={invalid} onChange={change} />;
}

const TYPE_WIDGET: Widgets = { "MissionSpec.controller": { component: TypeControl } };

/** Settings people change first. The others are one click further away. */
const MAIN: Partial<Record<ControllerType, string[]>> = {
  pid: ["kp", "ki", "kd"], firmware: ["kp", "ki", "kd"], lqr: ["tilt_max_deg", "rate_max_deg_s", "gimbal_max_deg"], indi: ["attitude_bandwidth", "rate_bandwidth"], mpc: ["horizon", "tilt_max_deg", "gimbal_max_deg"],
  mppi: ["samples", "horizon"], policy: ["checkpoint"],
};

const LABELS = {
  "PidSpec.kp": "Kp, on tilt", "PidSpec.ki": "Ki, on its sum", "PidSpec.kd": "Kd, on rate", "FirmwareSpec.kp": "Kp, on tilt", "FirmwareSpec.ki": "Ki, on its sum", "FirmwareSpec.kd": "Kd, on rate",
  "FirmwareSpec.opens_parachute": "Opens the parachute",
  "PolicySpec.checkpoint": "Training", "EstimatorSpec.type": "Attitude from", "EstimatorSpec.rate": "Filter rate", "GuidanceSpec.type": "Hold", "GuidanceSpec.profile": "Attitudes", tilt_max_deg: "Tilt allowed",
  rate_max_deg_s: "Rate allowed", gimbal_max_deg: "Deflection allowed",
};
const CHOICES = {
  "EstimatorSpec.type": [
    { value: "truth", label: "Perfect knowledge" }, { value: "noisy", label: "Perfect, with noisy rates" }, { value: "mahony", label: "Mahony filter", hint: "firmware" }, { value: "ekf", label: "Kalman filter" },
  ],
  "GuidanceSpec.type": [
    { value: "vertical", label: "Vertical" }, { value: "launch_attitude", label: "Attitude at launch" }, { value: "attitude_profile", label: "A schedule" }, { value: "return_to_pad", label: "Over the pad" },
  ],
};

const RETURN = ["position_gain", "velocity_gain", "max_lean_deg"];
const GUIDANCE_OMIT: Record<Mission["guidance"]["type"], string[]> = { vertical: ["profile", ...RETURN], launch_attitude: ["profile", ...RETURN], attitude_profile: RETURN, return_to_pad: ["profile"] };

/** The flight computer: what moves the nozzle, what it knows, and what it is after. */
export function Control({ schema, mission, usual, errors, onChange, steering }: ControlProps) {
  const { controller, estimator, guidance } = mission;
  const allButController = useMemo(() => Object.keys(schema.properties ?? {}).filter((name) => name !== "controller"), [schema]);
  const { model } = CONTROLLERS[controller.type];
  const main = MAIN[controller.type] ?? [];
  const fields = Object.keys(schema.$defs?.[model]?.properties ?? {}).filter((name) => name !== "type");
  const rest = fields.filter((name) => !main.includes(name));
  // What is wrong with the choice itself stands next to it.
  const [ofType, others] = [errors.filter((e) => e.path === "controller"), errors.filter((e) => e.path !== "controller")];
  const settings = (omit: string[]) => (
    <SchemaForm schema={schema} model={model} at="controller" value={controller} defaults={usual.controller.type === controller.type ? usual.controller : undefined} errors={others} omit={omit} lead={main} labels={LABELS} onChange={(next) => onChange({ ...mission, controller: next })} />
  );
  /** A new attitude follows a second after the last one. */
  const timed = (knots: Mission["guidance"]["profile"]) => knots.map((knot, i) => (i >= guidance.profile.length && knot.time === null ? { ...knot, time: i === 0 ? 0 : (knots[i - 1]!.time ?? 0) + 1 } : knot));
  const weak = "kp" in controller && steering?.min_gain != null && controller.kp < steering.min_gain;
  // The first field is about the type alone. Other gains have marks of their own.
  const typed = usual.controller.type === controller.type ? { ...usual, controller } : usual;
  return (
    <div className={styles.fields}>
      <SchemaForm schema={schema} value={mission} defaults={typed} errors={ofType} omit={allButController} widgets={TYPE_WIDGET} onChange={onChange} />
      {main.length > 0 && settings(rest)}
      {weak && (
        <p className={styles.hint}>
          Towards burnout the air pushes harder than this Kp holds against. It takes {formatNumber(steering.min_gain, 2)}{hasPage("design") && <>, see <a href={href("design", [], { view: "steering" })}>thrust vectoring</a></>}.
        </p>
      )}
      {rest.length > 0 && (
        <Block title="Details" quiet defaultOpen={false}>
          {settings(main)}
        </Block>
      )}
      {controller.type !== "none" && (
        <>
          <SchemaForm schema={schema} model="EstimatorSpec" at="estimator" value={estimator} defaults={usual.estimator} errors={errors} omit={estimator.type === "truth" || estimator.type === "noisy" ? ["rate"] : []} labels={LABELS} choices={CHOICES} onChange={(next) => onChange({ ...mission, estimator: next })} />
          <SchemaForm schema={schema} model="GuidanceSpec" at="guidance" value={guidance} defaults={usual.guidance} errors={errors} omit={GUIDANCE_OMIT[guidance.type]} lead={["type", ...RETURN]} labels={LABELS} choices={CHOICES} onChange={(next) => onChange({ ...mission, guidance: { ...next, profile: timed(next.profile) } })} />
        </>
      )}
    </div>
  );
}

/** "PID, Mahony filter, vertical" */
export function controlText({ controller, estimator, guidance }: Mission): string {
  if (controller.type === "none") return "Nozzle stays centred";
  const word = (key: keyof typeof CHOICES, value: string) => CHOICES[key].find((o) => o.value === value)!.label;
  const [filter, hold] = [word("EstimatorSpec.type", estimator.type), word("GuidanceSpec.type", guidance.type)];
  return [CONTROLLERS[controller.type].name, filter, hold.charAt(0).toLowerCase() + hold.slice(1)].join(", ");
}
