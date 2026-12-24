import { api } from "../../../api/client";
import type { FieldError, JsonSchema, TrainingCheck } from "../../../api/types";
import type { Change } from "../../../domain/changes";
import { Presets } from "../../../domain/Presets";
import { useRunsStore } from "../../../state/runs";
import { CloseIcon, IconButton, Notice } from "../../../ui";
import { setTraining, startFrom, type Setup } from "../page";
import { Algorithm } from "./Algorithm";
import { ALGORITHMS } from "./algorithms";
import { Budget } from "./Budget";
import { Network } from "./Network";
import { Part } from "./Part";
import { Spread } from "./Spread";
import { Task } from "./Task";
import { algorithmText, budgetText, isUnder, policyText, spreadText, taskText, type Advice, type TrainingSetup } from "./training";

interface SetupPaneProps {
  schema: JsonSchema;
  setup: Setup;
  changes: readonly Change[];
  /** Mistakes in the settings, by path. */
  errors: readonly FieldError[];
  /** Name of the next run if nobody gives it one. */
  suggestion: string;
  check: TrainingCheck | null;
  advice: Advice | null;
}

/** Everything about a training except the vehicle. */
export function SetupPane({ schema, setup, changes, errors, suggestion, check, advice }: SetupPaneProps) {
  const { training, origin } = setup;
  const change = (next: TrainingSetup) => setTraining(setup, next);
  const under = (...roots: string[]) => errors.filter((e) => roots.some((root) => isUnder(e.path, root)));
  const common = { schema, training, usual: origin.training, errors, onChange: change };
  return (
    <div>
      <Presets
        files={api.trainings} folder="configs/training" noun="training" done="trained" hint={({ algorithm }) => (algorithm ? ALGORITHMS[algorithm].name : undefined)}
        origin={origin} changes={changes} settings={training} onUndo={() => startFrom(origin)}
        onLoad={(file) => startFrom(file && { preset: file.preset, name: file.name, training: { ...file.settings, name: "" } })}
      />
      {training.init_from && <Beginning run={training.init_from} onForget={() => change({ ...training, init_from: null })} />}
      <Part id="task" title="Task" summary={taskText(training)} errors={under("task")}>
        <Task {...common} />
      </Part>
      <Part id="algorithm" title="Algorithm" summary={algorithmText(training)} errors={under("algorithm")}>
        <Algorithm {...common} advice={advice} />
      </Part>
      <Part id="policy" title="Policy" summary={policyText(training)} errors={under("policy")}>
        <Network {...common} check={check} />
      </Part>
      <Part id="spread" title="Rockets and air" summary={spreadText(training)} errors={under("randomization", "randomization_ramp", "environment", "estimator")}>
        <Spread {...common} />
      </Part>
      <Part id="budget" title="Budget" summary={budgetText(training)} errors={under("num_envs", "iterations", "max_env_steps", "max_minutes", "eval_every", "eval_episodes", "snapshot_envs", "sim_dt", "seed", "device", "name")}>
        <Budget {...common} suggestion={suggestion} />
      </Part>
    </div>
  );
}

/** The policy that it goes on from, instead of a network that knows nothing. */
function Beginning({ run, onForget }: { run: string; onForget: () => void }) {
  const name = useRunsStore((s) => s.runs.find((r) => r.id === run)?.name);
  return (
    <Notice actions={<IconButton icon={CloseIcon} size="sm" label="Start with a network that knows nothing" onClick={onForget} />}>
      Goes on from the best policy of {name ?? run}. The network has to stay as it is.
    </Notice>
  );
}
