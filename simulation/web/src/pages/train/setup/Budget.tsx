import { useMemo } from "react";
import { SchemaForm } from "../../../form";
import { Block } from "../../../form/Block";
import { useMeta } from "../../../state/catalog";
import { Field, TextField } from "../../../ui";
import styles from "../train.module.css";
import type { PartOfSetup } from "./Task";

const MAIN = ["num_envs", "iterations", "max_minutes"];
const EVALUATION = ["eval_every", "eval_episodes", "snapshot_envs"];
const REST = ["max_env_steps", "sim_dt", "seed", "device"];
const LABELS = { num_envs: "Rockets at once", iterations: "Iterations", max_minutes: "Time limit", max_env_steps: "Limit of control steps", eval_every: "Iterations between them", eval_episodes: "Flights", snapshot_envs: "Of these in the gym", sim_dt: "Physics step", seed: "Random seed", device: "Runs on" };

interface BudgetProps extends PartOfSetup {
  /** Name of the run when nobody gives it another one. */
  suggestion: string;
}

/** How much is flown, and how often the policy is tested. */
export function Budget({ schema, training, usual, errors, onChange, suggestion }: BudgetProps) {
  const { data: meta } = useMeta();
  const devices = meta?.devices ?? [];
  const choices = useMemo(() => ({ device: devices.map((d) => ({ value: d, label: d })) }), [devices]);
  const all = Object.keys(schema.properties ?? {});
  const only = (names: readonly string[]) => (
    <SchemaForm schema={schema} value={training} defaults={usual} errors={errors.filter((e) => names.includes(e.path))} omit={all.filter((name) => !names.includes(name) || (name === "device" && devices.length < 2))} lead={names} labels={LABELS} choices={choices} onChange={onChange} />
  );
  return (
    <div className={styles.fields}>
      {only(MAIN)}
      <Block title="Evaluations" quiet meta={`every ${training.eval_every} iterations`} defaultOpen={false}>
        {only(EVALUATION)}
        <p className={styles.hint}>The same flights every time, at the full spread, for the unguided rocket and the PID as well.</p>
      </Block>
      <Block title="Details" quiet defaultOpen={false}>
        {only(REST)}
      </Block>
      <Field label="Name">{(id) => <TextField id={id} value={training.name} placeholder={suggestion} onChange={(name) => onChange({ ...training, name })} />}</Field>
    </div>
  );
}
