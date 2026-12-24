import type { TrainingSpec } from "../../../api/specs";
import type { AlgorithmSpec } from "../../../api/types";

export type AlgorithmType = AlgorithmSpec["type"];

/** Settings of a training that depend on how fast its algorithm learns. */
export type Pace = Pick<TrainingSpec, "num_envs" | "iterations" | "eval_every">;

/** What a person needs to know to choose an algorithm, and what it starts with. */
export interface AlgorithmInfo<T extends AlgorithmType = AlgorithmType> {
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
  /** Settings that have taught the Atlas in a few minutes, as in configs/training. The others are those of the schema. */
  settings: Partial<Extract<AlgorithmSpec, { type: T }>>;
  pace: Pace;
}

export const ALGORITHMS: { [T in AlgorithmType]: AlgorithmInfo<T> } = {
  bptt: {
    name: "BPTT", title: "Backpropagation through time", model: "BpttSpec", hint: "start here, v1's method",
    uses: "Exact gradients through the simulator: how every command changes what the sensors see and how the rocket turns.",
    flights: "Few", effort: 2,
    fails: "The window is long. An unguided rocket magnifies a small error a thousandfold during the burn, and its gradient too.",
    settings: { horizon: 32, learning_rate: 0.01 }, pace: { num_envs: 256, iterations: 120, eval_every: 10 },
  },
  shac: {
    name: "SHAC", title: "Short-horizon actor-critic", model: "ShacSpec", hint: "looks further ahead",
    uses: "The same gradients through a short window, and a critic that has learned what comes after it.",
    flights: "Few", effort: 2,
    fails: "The critic is wrong. It pays off when the cost comes late or all at once, as in a landing.",
    settings: { horizon: 32, actor_lr: 0.01, critic_lr: 0.005, critic_iterations: 4 }, pace: { num_envs: 256, iterations: 120, eval_every: 10 },
  },
  ppo: {
    name: "PPO", title: "Proximal policy optimisation", model: "PpoSpec", hint: "needs no gradients",
    uses: "Random variations of its commands, and a critic that says which of them turned out well. It knows nothing about the physics.",
    flights: "Many", effort: 4,
    fails: "There are few rockets: then chance drowns out what it could learn. Otherwise it is slow, but it gets there.",
    settings: { horizon: 32, learning_rate: 0.001 }, pace: { num_envs: 256, iterations: 250, eval_every: 10 },
  },
  sac: {
    name: "SAC", title: "Soft actor-critic", model: "SacSpec", hint: "reuses every flight",
    uses: "Every control step that it remembers, many times over, judged by two critics. It needs no gradients either.",
    flights: "Some, much computing", effort: 3,
    fails: "The policy sees only one moment. The critics then mistake the lag of the servo for chance. It cannot train recurrent networks.",
    settings: { learning_rate: 0.001, tau: 0.02, batch: 512, updates_per_step: 4 }, pace: { num_envs: 256, iterations: 50, eval_every: 10 },
  },
  es: {
    name: "ES", title: "Evolution strategy", model: "EsSpec", hint: "tries out variations",
    uses: "The total reward of whole flights with slightly different weights, and nothing else.",
    flights: "Most", effort: 5,
    fails: "The policy has more than a few hundred weights. It is made for linear ones, which are like the gains of a PID.",
    settings: { variant: "cma", population: 16, episodes: 32, sigma: 0.3 }, pace: { num_envs: 512, iterations: 60, eval_every: 5 },
  },
  imitation: {
    name: "Imitation", title: "Imitation of an expert", model: "ImitationSpec", hint: "copies a controller",
    uses: "What a model-based controller, which knows the true state of the rocket, would have done in its place.",
    flights: "Fewest", effort: 1,
    fails: "The expert is not good enough, because it hardly gets better than that.",
    settings: {}, pace: { num_envs: 256, iterations: 40, eval_every: 5 },
  },
};

export const ALGORITHM_TYPES = Object.keys(ALGORITHMS) as AlgorithmType[];
