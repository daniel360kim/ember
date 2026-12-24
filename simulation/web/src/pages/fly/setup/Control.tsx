import { useMemo } from "react";
import type { Analysis, FieldError, JsonSchema } from "../../../api/types";
import { href } from "../../../app/router";
import { CONTROL_CHOICES, CONTROL_LABELS, CONTROLLERS, MAIN_SETTINGS, useSavedDesigns, type ControllerType } from "../../../domain/controllers";
import { SchemaForm, type WidgetProps, type Widgets } from "../../../form";
import { Block } from "../../../form/Block";
import { emptyValue, switchVariant } from "../../../form/schema";
import { equal } from "../../../lib/equal";
import { formatNumber } from "../../../lib/format";
import { Select, type SelectOption } from "../../../ui";
import { hasPage } from "../../registry";
import styles from "../fly.module.css";
import type { Mission } from "./mission";

interface ControlProps {
  schema: JsonSchema;
  mission: Mission;
  /** What the setup started from. */
  usual: Mission;
  errors: readonly FieldError[];
  onChange: (mission: Mission) => void;
  steering: Analysis["steering"];
}

const ABOUT: Record<ControllerType, string> = {
  none: "nozzle stays centred", pid: "as on the flight computer", lqr: "designed for the burn", indi: "from measured acceleration", mpc: "plans ahead", mppi: "tries out many plans", policy: "a trained network",
  firmware: "the C++ code itself",
};
const OPTIONS = (Object.keys(CONTROLLERS) as ControllerType[]).map((value): SelectOption<string> => ({ value, label: CONTROLLERS[value].name, hint: ABOUT[value] }));
/** Before the ids of files among the types. */
const SAVED = "file:";

/** Another type keeps the gains that both have. One that was saved on the Control page goes by its name until somebody changes it. */
function TypeControl({ value, onChange, shape, id, invalid }: WidgetProps<Mission["controller"]>) {
  const saved = useSavedDesigns();
  if (shape.kind !== "union") return null;
  const plain = (type: string) => shape.variants.find((v) => v.id === type)!;
  const file = equal(value, emptyValue(plain(value.type).shape)) ? undefined : saved.find((s) => equal(s.controller, value));
  const options = [...OPTIONS, ...saved.map((s) => ({ value: SAVED + s.id, label: s.name, hint: CONTROLLERS[s.controller.type].name, group: "Saved" }))];
  const change = (choice: string) => {
    const chosen = saved.find((s) => SAVED + s.id === choice);
    // After a saved one, the name of a type stands for its usual gains.
    onChange(chosen?.controller ?? ((file ? emptyValue(plain(choice).shape) : switchVariant(plain(choice), value)) as Mission["controller"]));
  };
  return <Select id={id} options={options} value={file ? SAVED + file.id : value.type} invalid={invalid} onChange={change} />;
}

const TYPE_WIDGET: Widgets = { "MissionSpec.controller": { component: TypeControl } };

const RETURN = ["position_gain", "velocity_gain", "max_lean_deg"];
const GUIDANCE_OMIT: Record<Mission["guidance"]["type"], string[]> = { vertical: ["profile", ...RETURN], launch_attitude: ["profile", ...RETURN], attitude_profile: RETURN, return_to_pad: ["profile"] };

/** The flight computer: what moves the nozzle, what it knows, and what it is after. */
export function Control({ schema, mission, usual, errors, onChange, steering }: ControlProps) {
  const { controller, estimator, guidance } = mission;
  const allButController = useMemo(() => Object.keys(schema.properties ?? {}).filter((name) => name !== "controller"), [schema]);
  const { model } = CONTROLLERS[controller.type];
  const main = MAIN_SETTINGS[controller.type] ?? [];
  const fields = Object.keys(schema.$defs?.[model]?.properties ?? {}).filter((name) => name !== "type");
  const rest = fields.filter((name) => !main.includes(name));
  // What is wrong with the choice itself stands next to it.
  const [ofType, others] = [errors.filter((e) => e.path === "controller"), errors.filter((e) => e.path !== "controller")];
  const settings = (omit: string[]) => (
    <SchemaForm schema={schema} model={model} at="controller" value={controller} defaults={usual.controller.type === controller.type ? usual.controller : undefined} errors={others} omit={omit} lead={main} labels={CONTROL_LABELS} onChange={(next) => onChange({ ...mission, controller: next })} />
  );
  /** A new attitude follows a second after the last one. */
  const timed = (knots: Mission["guidance"]["profile"]) => knots.map((knot, i) => (i >= guidance.profile.length && knot.time === null ? { ...knot, time: i === 0 ? 0 : (knots[i - 1]!.time ?? 0) + 1 } : knot));
  const weak = "kp" in controller && steering?.min_gain != null && controller.kp < steering.min_gain;
  // The first field is about the type alone. Other gains have marks of their own.
  const typed = usual.controller.type === controller.type ? { ...usual, controller } : usual;
  const saved = useSavedDesigns();
  /** A saved controller comes with the attitude filter it was designed with. */
  const choose = (next: Mission) => onChange({ ...next, estimator: saved.find((s) => s.controller === next.controller)?.estimator ?? next.estimator });
  return (
    <div className={styles.fields}>
      <SchemaForm schema={schema} value={mission} defaults={typed} errors={ofType} omit={allButController} widgets={TYPE_WIDGET} onChange={choose} />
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
          <SchemaForm schema={schema} model="EstimatorSpec" at="estimator" value={estimator} defaults={usual.estimator} errors={errors} omit={estimator.type === "truth" || estimator.type === "noisy" ? ["rate"] : []} labels={CONTROL_LABELS} choices={CONTROL_CHOICES} onChange={(next) => onChange({ ...mission, estimator: next })} />
          <SchemaForm schema={schema} model="GuidanceSpec" at="guidance" value={guidance} defaults={usual.guidance} errors={errors} omit={GUIDANCE_OMIT[guidance.type]} lead={["type", ...RETURN]} labels={CONTROL_LABELS} choices={CONTROL_CHOICES} onChange={(next) => onChange({ ...mission, guidance: { ...next, profile: timed(next.profile) } })} />
        </>
      )}
    </div>
  );
}

/** "PID, Mahony filter, vertical" */
export function controlText({ controller, estimator, guidance }: Mission): string {
  if (controller.type === "none") return "Nozzle stays centred";
  const word = (key: keyof typeof CONTROL_CHOICES, value: string) => CONTROL_CHOICES[key].find((o) => o.value === value)!.label;
  const [filter, hold] = [word("EstimatorSpec.type", estimator.type), word("GuidanceSpec.type", guidance.type)];
  return [CONTROLLERS[controller.type].name, filter, hold.charAt(0).toLowerCase() + hold.slice(1)].join(", ");
}
