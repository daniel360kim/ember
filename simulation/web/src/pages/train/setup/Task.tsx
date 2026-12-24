import type { FieldError, JsonSchema } from "../../../api/types";
import { CONTROL_CHOICES } from "../../../domain/controllers";
import styles from "../train.module.css";
import type { TrainingSetup } from "./training";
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
  start: "Flights start", initial_tilt_deg: "Leaning up to", initial_rate_deg_s: "Turning up to", max_tilt_deg: "Lost beyond", guidance: "Attitude to hold", weights: "Cost of", "GuidanceSpec.type": "Hold", "GuidanceSpec.profile": "Attitudes",
  altitude: "From a height of", descent_speed: "Falling at", lateral_offset: "Beside the pad up to", ignition_authority: "May shift ignition by", touchdown_speed: "Lands below", touchdown_tilt_deg: "Upright within",
  "CostWeights.tilt": "Tilt", "CostWeights.rate": "Turning rate", "CostWeights.roll_rate": "Roll rate", "CostWeights.gimbal": "Nozzle angle", "CostWeights.gimbal_rate": "Nozzle motion", "CostWeights.drift": "Distance", "CostWeights.drift_velocity": "Sideways speed",
  "CostWeights.alive": "Reward for flying", "CostWeights.failure": "Loss of the rocket", "CostWeights.terminal": "State at the end",
};
const CHOICES = {
  start: [{ value: "pad", label: "On the pad" }, { value: "flight", label: "In the burn" }, { value: "mixed", label: "Both" }],
  ...CONTROL_CHOICES,
};

/** What the policy is to learn, and what counts as good. */
export function Task(props: PartOfSetup) {
  const { type } = props.training.task;
  return (
    <div className={styles.fields}>
      <Variant {...props} field="task" options={TASKS} model={type === "ascent" ? "AscentTask" : "LandingTask"} main={MAIN[type]} labels={LABELS} choices={CHOICES} />
    </div>
  );
}
