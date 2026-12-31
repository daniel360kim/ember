import { useMemo } from "react";
import type { PolicyNetSpec } from "../../../api/specs";
import type { TrainingCheck } from "../../../api/types";
import { SchemaForm, type WidgetProps, type Widgets } from "../../../form";
import { cx } from "../../../lib/dom";
import { formatNumber } from "../../../lib/format";
import { Notice, tip } from "../../../ui";
import { ACTIONS, FEATURES, sizeProblem, type Feature } from "../../../domain/network";
import styles from "../train.module.css";
import { AdviceNotice } from "./AdviceNotice";
import type { PartOfSetup } from "./Task";
import type { Advice } from "./training";

const LEAD = ["type", "hidden", "activation", "observations", "history", "action", "residual_base", "residual_scale"];
const LABELS = { type: "Network", hidden: "Hidden layers", activation: "Activation", observations: "Sees", history: "Control steps seen", action: "Says", residual_base: "Corrects", residual_scale: "By up to" };
const CHOICES = {
  "PolicyNetSpec.type": [{ value: "mlp", label: "Feed-forward", hint: "MLP" }, { value: "gru", label: "Recurrent", hint: "GRU, remembers" }, { value: "linear", label: "Linear", hint: "gains only" }],
  "PolicyNetSpec.action": (Object.keys(ACTIONS) as PolicyNetSpec["action"][]).map((value) => ({ value, label: ACTIONS[value].label, hint: ACTIONS[value].hint })),
};

/** Signals to choose from, with a warning at those that the flight computer does not have. */
function SeesControl({ value, onChange }: WidgetProps<Feature[]>) {
  const names = Object.keys(FEATURES) as Feature[];
  return (
    <div className={styles.sees}>
      <p>Sees</p>
      <div role="group" aria-label="What the policy sees">
        {names.map((name) => {
          const { name: label, about, missing } = FEATURES[name];
          const on = value.includes(name);
          return (
            // The order of the schema, whatever the order of the clicks: a policy with other inputs is another one.
            <button key={name} type="button" className={cx(styles.signal, missing && styles.unmeasured)} aria-pressed={on} onClick={() => onChange(names.filter((n) => (n === name ? !on : value.includes(n))))} {...tip(about)}>
              {label}
            </button>
          );
        })}
      </div>
    </div>
  );
}

const WIDGETS: Widgets = { "PolicyNetSpec.observations": { component: SeesControl, block: "bare" } };

interface NetworkProps extends PartOfSetup {
  check: TrainingCheck | null;
  advice: Advice | null;
}

/** The network: its size, what goes in and what comes out. */
export function Network({ schema, training, usual, errors, onChange, check, advice }: NetworkProps) {
  const { policy } = training;
  const omit = useMemo(() => [...(policy.type === "linear" ? ["hidden", "activation"] : policy.type === "gru" && policy.hidden.length < 2 ? ["activation"] : []), ...(policy.action === "residual" || policy.action === "mount" ? [] : ["residual_base", "residual_scale"])], [policy.type, policy.action, policy.hidden.length]);
  const missing = policy.observations.filter((name) => FEATURES[name].missing);
  const big = check && sizeProblem(check.cost);
  return (
    <div className={styles.fields}>
      <SchemaForm schema={schema} model="PolicyNetSpec" at="policy" value={policy} defaults={usual.policy} errors={errors} lead={LEAD} omit={omit} labels={LABELS} choices={CHOICES} widgets={WIDGETS} onChange={(next) => onChange({ ...training, policy: next })} />
      {check && (
        <p className={styles.hint}>
          <span className="num">{check.weights.toLocaleString("en-US")}</span> weights, <span className="num">{formatNumber(100 * check.cost.load, 2)} %</span> of the flight computer's time.
        </p>
      )}
      {missing.length > 0 && (
        <Notice tone="warn">
          The flight computer cannot measure {missing.map((name) => FEATURES[name].name.toLowerCase()).join(" and ")} without GPS. Such a policy flies in the simulator only.
        </Notice>
      )}
      {big && <Notice tone="warn">{big.text}</Notice>}
      {advice && <AdviceNotice advice={advice} training={training} onChange={onChange} />}
    </div>
  );
}
