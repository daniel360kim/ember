import type { FieldError, JsonSchema } from "../../../api/types";
import { CONTROL_CHOICES, CONTROL_LABELS, RETURN_SETTINGS, UNUSED_GUIDANCE } from "../../../domain/controllers";
import { SchemaForm } from "../../../form";
import styles from "../train.module.css";
import { withTask, type TrainingSetup } from "./training";
import { Variant } from "./Variant";

export interface PartOfSetup {
  schema: JsonSchema;
  training: TrainingSetup;
  /** What the setup started from. */
  usual: TrainingSetup;
  errors: readonly FieldError[];
  onChange: (training: TrainingSetup) => void;
}

const TASKS = [
  { value: "ascent", label: "Stay upright", hint: "while the motor burns" },
  { value: "landing", label: "Land", hint: "tail first, on a motor" },
] as const;

const MAIN = { ascent: ["start", "initial_tilt_deg", "initial_rate_deg_s"], landing: ["altitude", "descent_speed", "initial_tilt_deg", "ignition_authority"] };

const LABELS = {
  start: "Flights start", initial_tilt_deg: "Leaning up to", initial_rate_deg_s: "Turning up to", max_tilt_deg: "Lost beyond", weights: "Cost of",
  altitude: "From a height of", descent_speed: "Falling at", lateral_offset: "Beside the pad", ignition_authority: "May shift ignition by", touchdown_speed: "Lands below", touchdown_tilt_deg: "Upright within",
  "CostWeights.tilt": "Tilt", "CostWeights.rate": "Turning rate", "CostWeights.roll_rate": "Roll rate", "CostWeights.gimbal": "Nozzle angle", "CostWeights.gimbal_rate": "Nozzle motion", "CostWeights.drift": "Distance", "CostWeights.drift_velocity": "Sideways speed",
  "CostWeights.alive": "Reward for flying", "CostWeights.failure": "Loss of the rocket", "CostWeights.terminal": "State at the end",
};
const CHOICES = { start: [{ value: "pad", label: "On the pad" }, { value: "flight", label: "In the burn" }, { value: "mixed", label: "Both" }] };

const GUIDANCE = ["guidance"];
const GUIDANCE_LEAD = ["type", ...RETURN_SETTINGS];

/** What the policy is to learn, and what counts as good. */
export function Task(props: PartOfSetup) {
  const { schema, training, usual, errors, onChange } = props;
  const { task } = training;
  return (
    <div className={styles.fields}>
      <Variant {...props} field="task" options={TASKS} model={task.type === "ascent" ? "AscentTask" : "LandingTask"} main={MAIN[task.type]} labels={LABELS} choices={CHOICES} apart={GUIDANCE} onType={(type) => onChange(withTask(schema, training, usual, type))}>
        {task.type === "ascent" && (
          <SchemaForm
            schema={schema} model="GuidanceSpec" at="task.guidance" value={task.guidance} defaults={usual.task.type === "ascent" ? usual.task.guidance : undefined} errors={errors} omit={UNUSED_GUIDANCE[task.guidance.type]} lead={GUIDANCE_LEAD}
            labels={CONTROL_LABELS} choices={CONTROL_CHOICES} onChange={(guidance) => onChange({ ...training, task: { ...task, guidance } })}
          />
        )}
      </Variant>
    </div>
  );
}
