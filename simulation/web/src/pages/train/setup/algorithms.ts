import type { TrainingSpec } from "../../../api/specs";
import type { AlgorithmSpec } from "../../../api/types";

export type AlgorithmType = AlgorithmSpec["type"];

/** Settings of a training that depend on how fast its algorithm learns. */
export type Pace = Pick<TrainingSpec, "num_envs" | "iterations" | "eval_every">;

/** What a person needs to know to choose an algorithm, and what it starts with. */
interface AlgorithmInfo {
  name: string;
  /** The name written out. */
  title: string;
  /** Name of its settings in the schema. */
  model: string;
  /** Next to its name in a list. */
  hint: string;
  /** Where it learns from. */
  uses: string;
  /** How many flights it takes, in words and from 1 to 5. */
  flights: string;
  effort: number;
  /** When it does not work. */
  fails: string;
  pace: Pace;
}

export const ALGORITHMS: Record<AlgorithmType, AlgorithmInfo> = {
  bptt: {
    name: "BPTT", title: "Backpropagation through time", model: "BpttSpec", hint: "start here, v1's method",
    uses: "Gradients of the simulator, from every command to what the sensors see afterwards.",
    flights: "Few", effort: 2,
    fails: "The window is long. An unguided rocket magnifies small errors a thousandfold, and gradients with them.",
    pace: { num_envs: 256, iterations: 120, eval_every: 10 },
  },
  shac: {
    name: "SHAC", title: "Short-horizon actor-critic", model: "ShacSpec", hint: "looks further ahead",
    uses: "The same gradients, and a critic that has learned what comes after the window.",
    flights: "Few", effort: 2,
    fails: "The critic is wrong. It pays off when the cost comes late or all at once, as in a landing.",
    pace: { num_envs: 256, iterations: 120, eval_every: 10 },
  },
  ppo: {
    name: "PPO", title: "Proximal policy optimisation", model: "PpoSpec", hint: "needs no gradients",
    uses: "No gradients of the simulator. It varies its commands at random, and a critic says what turned out well.",
    flights: "Many", effort: 4,
    fails: "There are few rockets: chance drowns out what it could learn. Otherwise it is slow, but gets there.",
    pace: { num_envs: 256, iterations: 250, eval_every: 10 },
  },
  sac: {
    name: "SAC", title: "Soft actor-critic", model: "SacSpec", hint: "reuses every flight",
    uses: "No gradients of the simulator. Two critics judge every step that it remembers, many times over.",
    flights: "Some, much computing", effort: 3,
    fails: "The policy sees only one moment: the critics mistake the lag of the servo for chance. Not for recurrent networks.",
    pace: { num_envs: 256, iterations: 50, eval_every: 10 },
  },
  es: {
    name: "ES", title: "Evolution strategy", model: "EsSpec", hint: "tries out variations",
    uses: "No gradients at all, only the total reward of whole flights with slightly different weights.",
    flights: "Most", effort: 5,
    fails: "The policy has more than a few hundred weights. It is made for linear ones, like the gains of a PID.",
    pace: { num_envs: 512, iterations: 60, eval_every: 5 },
  },
  imitation: {
    name: "Imitation", title: "Imitation of an expert", model: "ImitationSpec", hint: "copies a controller",
    uses: "Gradients of its difference to a model-based controller that knows the true state of the rocket.",
    flights: "Fewest", effort: 1,
    fails: "The expert is not good. The policy hardly gets better than that.",
    pace: { num_envs: 256, iterations: 40, eval_every: 5 },
  },
};

export const ALGORITHM_TYPES = Object.keys(ALGORITHMS) as AlgorithmType[];
