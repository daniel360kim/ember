import { Button, Notice } from "../../../ui";
import styles from "../train.module.css";
import { ALGORITHM_TYPES, ALGORITHMS, type AlgorithmType } from "./algorithms";
import type { PartOfSetup } from "./Task";
import { withAlgorithm, type Advice } from "./training";
import { Variant } from "./Variant";

const OPTIONS = ALGORITHM_TYPES.map((value) => ({ value, label: ALGORITHMS[value].name, hint: ALGORITHMS[value].hint }));

const MAIN: Record<AlgorithmType, string[]> = {
  bptt: ["learning_rate", "horizon"], shac: ["actor_lr", "horizon"], ppo: ["learning_rate", "horizon"], sac: ["learning_rate", "updates_per_step"], es: ["variant", "population", "episodes", "sigma"], imitation: ["expert", "learning_rate"],
};

const LABELS = {
  learning_rate: "Step size", actor_lr: "Step size", critic_lr: "Step size of the critic", horizon: "Window", grad_clip: "Longest gradient", gamma: "Discount", lam: "Lambda", critic_iterations: "Passes of the critic", target_smoothing: "Slowness of its copy",
  epochs: "Passes over the data", minibatches: "Parts per pass", clip: "Largest change", entropy: "Bonus for exploring", value_coef: "Weight of the critic", target_kl: "Change per iteration", initial_std: "First exploration", buffer: "Remembers", batch: "Learns from",
  tau: "Speed of the copy", updates_per_step: "Learns per step", warmup: "Random steps first", target_entropy: "Randomness wanted", variant: "Search", population: "Candidates", sigma: "First radius", episodes: "Flights of each", expert: "Expert", expert_fraction: "Flown by it at first",
};

const CHOICES = {
  variant: [{ value: "cma", label: "CMA-ES", hint: "up to 1000 weights" }, { value: "openai", label: "OpenAI-ES", hint: "any size" }],
};

interface AlgorithmProps extends PartOfSetup {
  advice: Advice | null;
}

/** How it learns. */
export function Algorithm({ advice, ...props }: AlgorithmProps) {
  const { schema, training, usual, onChange } = props;
  const { type } = training.algorithm;
  return (
    <div className={styles.fields}>
      <Variant {...props} field="algorithm" options={OPTIONS} model={ALGORITHMS[type].model} main={MAIN[type]} labels={LABELS} choices={CHOICES} onType={(next) => onChange(withAlgorithm(schema, training, usual, next))} />
      {advice && <AdviceNotice advice={advice} onTake={() => onChange(advice.apply(training))} />}
    </div>
  );
}

/** Something that would work better, and a button that does it. */
export const AdviceNotice = ({ advice, onTake }: { advice: Advice; onTake: () => void }) => (
  <Notice tone="warn" actions={<Button size="sm" onClick={onTake}>{advice.label}</Button>}>
    {advice.text}
  </Notice>
);
