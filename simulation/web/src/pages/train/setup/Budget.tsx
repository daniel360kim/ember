import { useMemo } from "react";
import type { WidgetProps, Widgets } from "../../../form";
import { Block } from "../../../form/Block";
import { plural } from "../../../lib/format";
import { useMeta } from "../../../state/catalog";
import { Field, NumberField, TextField } from "../../../ui";
import styles from "../train.module.css";
import { Fields } from "./Fields";
import type { PartOfSetup } from "./Task";

const MAIN = ["num_envs", "iterations", "max_minutes"];
const EVALUATION = ["eval_every", "eval_episodes", "snapshot_envs"];
const REST = ["max_env_steps", "sim_dt", "seed", "device"];
const LABELS = {
  num_envs: "Rockets at once", iterations: "Iterations", max_minutes: "Time limit", max_env_steps: "Step limit", eval_every: "Every", eval_episodes: "Flights", snapshot_envs: "In the gym", sim_dt: "Physics step", seed: "Random seed",
  device: "Runs on",
};

/** A limit that does not have to be there. */
const LimitControl = ({ value, onChange, shape, id, invalid }: WidgetProps<number | null>) =>
  shape.kind === "number" && <NumberField id={id} value={value} meta={shape.meta} {...shape.range} nullable placeholder="none" invalid={invalid} onChange={onChange} />;
const ITERATIONS = { unit: "iterations" };
const PeriodControl = ({ value, onChange, id, invalid }: WidgetProps<number>) => <NumberField id={id} value={value} meta={ITERATIONS} min={1} integer invalid={invalid} onChange={(v) => v !== null && onChange(v)} />;
const WIDGETS: Widgets = { "TrainingSpec.max_minutes": { component: LimitControl }, "TrainingSpec.max_env_steps": { component: LimitControl }, "TrainingSpec.eval_every": { component: PeriodControl } };

interface BudgetProps extends PartOfSetup {
  /** Name of the run when nobody gives it another one. */
  suggestion: string;
}

/** How much is flown, and how often the policy is tested. */
export function Budget({ suggestion, ...setup }: BudgetProps) {
  const { training, onChange } = setup;
  const { data: meta } = useMeta();
  const devices = meta?.devices ?? [];
  const choices = useMemo(() => ({ device: devices.map((d) => ({ value: d, label: d })) }), [devices]);
  const details = useMemo(() => REST.filter((name) => name !== "device" || devices.length > 1), [devices]);
  return (
    <div className={styles.fields}>
      <Fields {...setup} names={MAIN} labels={LABELS} widgets={WIDGETS} />
      <Block title="Evaluations" quiet meta={`every ${plural(training.eval_every, "iteration")}`} defaultOpen={false}>
        <Fields {...setup} names={EVALUATION} labels={LABELS} widgets={WIDGETS} />
        <p className={styles.hint}>The same flights every time, at the full spread, for the unguided rocket and the PID as well.</p>
      </Block>
      <Block title="Details" quiet defaultOpen={false}>
        <Fields {...setup} names={details} labels={LABELS} choices={choices} widgets={WIDGETS} />
      </Block>
      <Field label="Name">{(id) => <TextField id={id} value={training.name} placeholder={suggestion} onChange={(name) => onChange({ ...training, name })} />}</Field>
    </div>
  );
}
