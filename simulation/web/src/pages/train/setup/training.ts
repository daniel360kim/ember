import type { AscentTask, TrainingSpec, VehicleSpec } from "../../../api/specs";
import type { FieldError, JsonSchema } from "../../../api/types";
import { variedIn } from "../../../domain/parameters";
import { windText } from "../../../domain/weather";
import { emptyValue, modelShape, shapeOf } from "../../../form/schema";
import { formatNumber, plural } from "../../../lib/format";
import { FEATURES } from "../../../domain/network";
import { ALGORITHMS, type AlgorithmType, type Pace } from "./algorithms";

/** A training, for whatever vehicle is open. */
export type TrainingSetup = Omit<TrainingSpec, "vehicle">;

/**
 * Settings that teach any thrust-vectored rocket to stay upright in a few minutes, as in configs/training/atlas_bptt.yaml:
 * backpropagation through short windows, and a small network that sees only what the flight computer measures.
 */
export function usualTraining(schema: JsonSchema): TrainingSetup {
  const { vehicle: _, ...blank } = emptyValue(shapeOf(schema)) as TrainingSpec;
  const { environment } = blank;
  return {
    ...blank,
    ...freshAlgorithm(schema, "bptt"),
    name: "",
    environment: { ...environment, wind: { ...environment.wind, model: "log", speed: 2, reference_height: 2 }, turbulence: { ...environment.turbulence, model: "dryden", intensity: 0.15 } },
  };
}

/** An algorithm with the settings of the schema, which have taught the Atlas in a few minutes, and as many rockets and iterations as it takes. */
const freshAlgorithm = (schema: JsonSchema, type: AlgorithmType): Pick<TrainingSetup, "algorithm" | keyof Pace> => {
  const { model, pace } = ALGORITHMS[type];
  return { ...pace, algorithm: emptyValue(modelShape(schema, model)) as TrainingSetup["algorithm"] };
};

/** Another algorithm for the same task and network. Back at the one of `usual`, everything is as it was there. */
export function withAlgorithm(schema: JsonSchema, training: TrainingSetup, usual: TrainingSetup, type: AlgorithmType): TrainingSetup {
  if (type === training.algorithm.type) return training;
  const { algorithm, num_envs, iterations, eval_every } = usual;
  if (type === algorithm.type) return { ...training, algorithm, num_envs, iterations, eval_every };
  const next = { ...training, ...freshAlgorithm(schema, type) };
  // The covariance of thousands of weights could never be learned, so the server refuses it. The other variant takes any size.
  return next.algorithm.type === "es" && next.policy.type !== "linear" ? { ...next, algorithm: { ...next.algorithm, variant: "openai", sigma: 0.1 } } : next;
}

/** Another task. It brings its own weights and limits, because what is good in one is wrong in the other. */
export function withTask(schema: JsonSchema, training: TrainingSetup, usual: TrainingSetup, type: TrainingSetup["task"]["type"]): TrainingSetup {
  if (type === training.task.type) return training;
  return { ...training, task: type === usual.task.type ? usual.task : (emptyValue(modelShape(schema, type === "landing" ? "LandingTask" : "AscentTask")) as TrainingSetup["task"]) };
}

export interface Advice {
  text: string;
  /** Says what `apply` does. */
  label: string;
  apply: (training: TrainingSetup) => TrainingSetup;
}

const HEIGHT: readonly string[] = ["altitude", "position"];

/** What the task and the algorithm would get along with better. `weights`: of the network; null while nobody knows. */
export function adviceOn({ task, algorithm, policy }: TrainingSetup, weights: number | null): Advice | null {
  if (task.type === "landing" && !policy.observations.some((name) => HEIGHT.includes(name))) {
    return {
      text: "To land, it should know how high it is and how fast it falls. The barometer tells both.", label: "Let it see them",
      apply: (t) => ({ ...t, policy: { ...t.policy, observations: [...t.policy.observations, "altitude", "vertical_speed"] } }),
    };
  }
  if (algorithm.type === "es" && policy.type !== "linear" && (weights === null || weights > 300)) {
    return {
      text: "An evolution strategy takes very long to find the weights of a network this large.", label: "Make it linear",
      apply: (t) => ({ ...t, policy: { ...t.policy, type: "linear" }, algorithm: { ...algorithm, variant: "cma", sigma: 0.3 } }),
    };
  }
  if (algorithm.type === "sac" && policy.history < 3) {
    return { text: "With SAC the tilt ends up half as large when the policy also sees the two control steps before, which show the lag of the servo.", label: "Show them", apply: (t) => ({ ...t, policy: { ...t.policy, history: 3 } }) };
  }
  return null;
}

/** Whether a mistake belongs to this part of the document. */
export const isUnder = (path: string, root: string): boolean => path === root || path.startsWith(`${root}.`);

/** What only comes out when the job starts and can be said without the server, by the place in the form. */
export function problemsOf(training: TrainingSetup): FieldError[] {
  const { task, policy, algorithm, num_envs: rockets, randomization } = training;
  const found: FieldError[] = [];
  const at = (path: string, message: string) => found.push({ path, message });
  if (task.initial_tilt_deg >= task.max_tilt_deg) at("task.initial_tilt_deg", `Has to be less than the tilt that counts as lost, ${formatNumber(task.max_tilt_deg)}°`);
  if (policy.observations.length === 0) at("policy.observations", "Choose at least one. Without the tilt there is little it could do");
  if (policy.type === "gru" && policy.hidden.length === 0) at("policy.hidden", "A recurrent network needs at least one layer");
  if (policy.action === "residual" && policy.residual_base === null) at("policy.residual_base", "Say which controller it corrects");
  if (algorithm.type === "sac" && policy.type === "gru") at("policy.type", "SAC learns from single remembered steps, in which a recurrent network has no past. Use an MLP with some history");
  if (algorithm.type === "es" && rockets % algorithm.population !== 0) at("num_envs", `Has to be a multiple of the population, ${algorithm.population}. Best is ${algorithm.population * algorithm.episodes}, which flies all episodes at once`);
  for (const [name, { distribution, low, high }] of Object.entries(randomization?.enabled ? randomization.parameters : {})) {
    const highs = [high ?? low].flat();
    if (distribution !== "fixed" && [low].flat().some((v, i) => (highs[i] ?? highs[0]!) < v)) at(`randomization.parameters.${name}.high`, "Lies below the lower limit");
  }
  return found;
}

/** Name of the run while nobody has given it one. */
export function suggestedName({ algorithm, policy, task }: TrainingSetup, vehicle: VehicleSpec): string {
  const network = policy.type === "linear" ? "linear" : `${policy.type === "gru" ? "GRU " : ""}${policy.hidden.join("-")}`;
  return [vehicle.name, task.type === "landing" ? "landing" : "", ALGORITHMS[algorithm.type].name, network].filter(Boolean).join(" ");
}

// --- the closed parts of the form, in a few words --------------------------------------------------------

const STARTS: Record<AscentTask["start"], string> = { pad: "from the pad", flight: "in the burn", mixed: "from the pad and in the burn" };

export function taskText({ task }: TrainingSetup): string {
  const tilt = `${formatNumber(task.initial_tilt_deg, 2)}° off`;
  return task.type === "landing" ? `Land from ${formatNumber(task.altitude[0])} to ${formatNumber(task.altitude[1])} m` : `Stay upright, ${STARTS[task.start]}, ${tilt}`;
}

export const algorithmText = ({ algorithm }: TrainingSetup): string => ALGORITHMS[algorithm.type].title;

export function policyText({ policy }: TrainingSetup): string {
  const layers = policy.type === "linear" ? "Linear" : `${policy.type === "gru" ? "GRU" : "MLP"} ${policy.hidden.join("-")}`;
  return `${layers}, sees ${policy.observations.map((name) => FEATURES[name].name.toLowerCase()).join(", ")}`;
}

export function spreadText({ randomization, environment }: TrainingSetup): string {
  const count = randomization ? variedIn(randomization).length : 0;
  const varied = randomization === null ? "All varies as usual" : count === 0 ? "Nothing varies" : `${plural(count, "parameter")} vary`;
  return `${varied}, ${windText(environment)}`;
}

export const budgetText = ({ num_envs, iterations, max_minutes: limit }: TrainingSetup): string => `${num_envs} rockets, ${plural(iterations, "iteration")}${limit ? `, ${formatNumber(limit)} min at most` : ""}`;

// --- what it will take ---------------------------------------------------------------------------------------

/** Control steps that SAC and imitation fly between two changes of the policy, as in learn/algorithms. */
const FIXED_WINDOW = 64;

/** Control steps of all rockets together in an iteration. Flights that end early make it less. `longest`: steps of a whole flight. */
export function stepsPerIteration({ algorithm, num_envs: rockets }: TrainingSetup, longest: number): number {
  switch (algorithm.type) {
    case "bptt":
      return rockets * (algorithm.horizon ?? longest);
    case "shac":
    case "ppo":
      return rockets * algorithm.horizon;
    case "sac":
    case "imitation":
      return rockets * FIXED_WINDOW;
    case "es":
      return Math.ceil((algorithm.population * algorithm.episodes) / rockets) * rockets * longest;
  }
}

/** Control steps until the budget in iterations and steps is spent. */
export const totalSteps = (training: TrainingSetup, longest: number): number => Math.min(training.iterations * stepsPerIteration(training, longest), training.max_env_steps ?? Infinity);
