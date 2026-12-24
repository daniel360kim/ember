import type { EmberArray } from "../src/api/emb1";
import type { TrainingSpec, VehicleSpec } from "../src/api/specs";
import type { JsonSchema, MetricsRow, NetworkCost, RunInfo, TrainingCheck, TrainingSummary } from "../src/api/types";
import { complete, shapeOf } from "../src/form/schema";
import schemas from "./fixtures/schemas.json";
import { random } from "./random";
import { VEHICLES } from "./vehicles";

/** Training files, what a training measures on the way, and what its policies do. */

const shape = shapeOf(schemas.training as unknown as JsonSchema);
const completeTraining = (spec: object): TrainingSpec => complete(shape, spec) as TrainingSpec;

/** What the server keeps of a run: every default filled in, and the vehicle inline. */
export function trainedOn(config: Record<string, unknown>): TrainingSpec & { vehicle: VehicleSpec } {
  const vehicle = typeof config.vehicle === "string" ? VEHICLES[config.vehicle] : (config.vehicle as VehicleSpec);
  return { ...completeTraining({ ...config, vehicle: "" }), vehicle: vehicle! };
}

// --- files ---------------------------------------------------------------------------------------------

const files = new Map<string, { spec: TrainingSpec; description: string; modified: string }>();

export function keepTraining(id: string, spec: object, description = files.get(id)?.description ?? ""): { id: string; spec: TrainingSpec } {
  const kept = completeTraining(spec);
  files.set(id, { spec: kept, description, modified: new Date().toISOString() });
  return { id, spec: kept };
}

const breeze = { wind: { model: "log", speed: 2, reference_height: 2 }, turbulence: { model: "dryden", intensity: 0.15 } };
const ascent = { vehicle: "atlas", environment: breeze, task: { type: "ascent", start: "mixed" }, policy: { hidden: [64, 64], observations: ["attitude_error", "body_rate", "previous_action"] }, num_envs: 256 };
keepTraining("atlas-bptt", { name: "atlas bptt", ...ascent, algorithm: { type: "bptt", horizon: 32, learning_rate: 0.01 }, iterations: 120 }, "The one to start with.");
keepTraining("atlas-ppo", { name: "atlas ppo", ...ascent, algorithm: { type: "ppo", horizon: 32, learning_rate: 0.001 }, iterations: 250 }, "The same without gradients of the simulator.");
keepTraining("atlas-evolution", { name: "atlas evolution", ...ascent, policy: { type: "linear", observations: ["attitude_error", "body_rate"] }, algorithm: { type: "es", population: 16, episodes: 32, sigma: 0.3 }, num_envs: 512, iterations: 60, eval_every: 5 });

export const listTrainings = (): TrainingSummary[] =>
  [...files].map(([id, { spec, description, modified }]) => ({ id, name: spec.name, description, modified, vehicle: typeof spec.vehicle === "string" ? spec.vehicle : null, algorithm: spec.algorithm.type, task: spec.task.type }));
export const findTraining = (id: string): { id: string; spec: TrainingSpec } | null => (files.has(id) ? { id, spec: files.get(id)!.spec } : null);
export const dropTraining = (id: string): boolean => files.delete(id);

// --- learning ---------------------------------------------------------------------------------------------

type Noise = ReturnType<typeof random>;

/** What a policy gets out of the flights of an evaluation when it has learned this much, from 0 to 1. */
const figures = (skill: number, noise: Noise) => ({
  cost: 12.6 * Math.exp(-3.5 * skill) * Math.exp(0.05 * noise.normal()), success_rate: Math.min(1, Math.max(0.05, 1.03 * Math.tanh(2.4 * skill ** 1.5) + 0.004 * noise.normal())),
  tilt_mean: 44 * (1 - skill) + 4, tilt_p95: 34 * (1 - skill ** 3) + 11, tilt_final: 42 * (1 - skill) + 3,
});
const REFERENCE = {
  unguided: { cost: 12.59, success_rate: 0.047, tilt_mean: 44.7, tilt_p95: 46, tilt_final: 44.7 }, pid: { cost: 1.08, success_rate: 0.984, tilt_mean: 9.5, tilt_p95: 32.4, tilt_final: 7.2 },
};

/** Share of the budget after which the algorithm knows two thirds of what there is to know. */
const PACE: Record<TrainingSpec["algorithm"]["type"], number> = { bptt: 0.09, shac: 0.1, ppo: 0.22, sac: 0.2, es: 0.2, imitation: 0.05 };
export const skillAt = (iteration: number, { algorithm, iterations }: TrainingSpec): number => 1 - Math.exp(-iteration / (PACE[algorithm.type] * iterations));

const losses = (type: TrainingSpec["algorithm"]["type"], skill: number, noise: Noise): MetricsRow => {
  const falling = (from: number, to: number) => (from * (1 - skill) + to * skill) * Math.exp(0.15 * noise.normal());
  switch (type) {
    case "bptt":
      return { loss: falling(0.9, 0.02), gradient_norm: falling(4, 0.1), learning_rate: 0.01 * (1 - 0.9 * skill) };
    case "shac":
      return { actor_loss: falling(1.4, 0.05), critic_loss: falling(0.8, 0.12), gradient_norm: falling(5, 0.2), learning_rate: 0.01 * (1 - 0.9 * skill) };
    case "ppo":
      return { critic_loss: falling(0.9, 0.2), kl: 0.02 * Math.exp(0.2 * noise.normal()), std: 0.5 - 0.3 * skill, learning_rate: 0.001 * Math.exp(0.3 * noise.normal()) };
    case "sac":
      return { critic_loss: falling(0.6, 0.05), entropy: -2 + 0.2 * noise.normal(), temperature: falling(0.01, 0.002), value: 0.2 + 0.7 * skill };
    case "es":
      return { best_reward: -9 + 12 * skill, sigma: falling(0.3, 0.05) };
    case "imitation":
      return { loss: falling(0.4, 0.004), expert_fraction: Math.max(0, 0.5 - skill) };
  }
};

/** One row of metrics. Row 0 is the evaluation before any training. */
export function trainingRow(iteration: number, spec: TrainingSpec): MetricsRow {
  const noise = random(iteration + 1);
  const skill = skillAt(iteration, spec);
  const row: MetricsRow = { iteration, wall_time: iteration * 1.3, env_steps: iteration * spec.num_envs * 32 };
  if (iteration > 0) {
    const { cost, success_rate } = figures(0.92 * skill, noise);
    Object.assign(row, { steps_per_second: 6500 + 400 * noise.normal(), cost, reward: 3 - cost, episode_length: 60 + 190 * skill, success_rate, ...losses(spec.algorithm.type, skill, noise) });
  }
  if (iteration % spec.eval_every === 0 || iteration === spec.iterations) for (const [name, value] of Object.entries(figures(skill, noise))) row[`eval_${name}`] = value;
  return row;
}

/** The summary of a run with these rows. */
export function summaryOf(rows: readonly MetricsRow[]): RunInfo["summary"] {
  const last = rows.at(-1)!;
  const best = rows.filter((r) => typeof r.eval_cost === "number").reduce((a, b) => ((b.eval_cost as number) < (a.eval_cost as number) ? b : a));
  const of = (name: string) => best[`eval_${name}`] as number;
  return {
    goal: "held", success_rate: of("success_rate"), cost: of("cost"), tilt_mean_deg: of("tilt_mean"), tilt_p95_deg: of("tilt_p95"), iterations: last.iteration, env_steps: last.env_steps, minutes: (last.wall_time as number) / 60,
    best: { iteration: best.iteration, cost: of("cost"), success_rate: of("success_rate"), tilt_mean: of("tilt_mean"), tilt_p95: of("tilt_p95"), tilt_final: of("tilt_final") }, reference: REFERENCE,
  };
}

// --- policies ------------------------------------------------------------------------------------------------

const WIDTH: Record<string, string[]> = { attitude_error: ["x", "y"], body_rate: ["x", "y", "z"], attitude_integral: ["x", "y"], previous_action: ["x", "y"], velocity: ["x", "y", "z"], position: ["x", "y", "z"], specific_force: ["x", "y", "z"], reference_rate: ["x", "y"] };

function network({ observations, history, type, hidden }: TrainingSpec["policy"]): Pick<TrainingCheck, "inputs" | "sizes" | "weights" | "period" | "cost" | "obstacle"> {
  const now = observations.flatMap((name) => WIDTH[name]?.map((axis) => `${name}.${axis}`) ?? [name]);
  const inputs = Array.from({ length: history }, (_, k) => now.map((name) => (k === 0 ? name : `${name}@-${k}`))).flat();
  const sizes = [inputs.length, ...(type === "linear" ? [] : hidden), 2];
  const weights = sizes.slice(1).reduce((sum, n, i) => sum + (sizes[i]! + 1) * n * (type === "gru" && i < hidden.length ? 3 : 1), 0);
  const cost: NetworkCost = { flash: 4 * weights + 3000, ram: 4 * weights + 500, operations: 2 * weights, time: 1.8e-8 * weights + 4e-6, load: 100 * (1.8e-8 * weights + 4e-6), rule: "invented by the mock server" };
  const unknown = observations.filter((name) => name === "velocity" || name === "position");
  return { inputs, sizes, weights, period: 0.01, cost, obstacle: unknown.length > 0 ? `the policy sees ${unknown.join(" and ")}, which the flight computer cannot measure` : null };
}

/** Builds nothing, but knows the refusal that people meet most often. */
export function checkTraining(spec: object): TrainingCheck | { path: string; message: string } {
  const training = completeTraining(spec);
  const facts = network(training.policy);
  if (training.algorithm.type === "es" && training.algorithm.variant === "cma" && facts.weights > 1000) return { path: "algorithm.variant", message: `the variant 'cma' cannot adapt ${facts.weights} weights; use the variant 'openai', or a smaller policy` };
  return { ...facts, episode: { steps: 440, seconds: 4.4 } };
}

const LIMIT = 0.087;
const POINTS = 41;
const MOMENTS = [0.1, 0.9, 1.7, 2.6, 3.3];

/** A policy that is nearly a PD controller, one side weaker than the other. */
export function policyMessage(spec: TrainingSpec, checkpoint: string, iteration: number): { header: Record<string, unknown>; arrays: Record<string, [EmberArray, number[]]> } {
  const axis = (largest: number) => Float32Array.from({ length: POINTS }, (_, i) => (2 * (i / (POINTS - 1)) - 1) * largest);
  const [tilt, rate] = [axis(0.21), axis(1.05)];
  const skill = skillAt(iteration, spec);
  const gains = MOMENTS.map(() => [[0.85 * skill, 0.2 * skill], [0.6 * skill, 0.17 * skill]] as const);
  const law = (kp: number, kd: number, limited: (v: number) => number) => [...rate].flatMap((r) => [...tilt].map((a) => limited(kp * a + kd * r)));
  const squashed = (v: number) => LIMIT * Math.tanh(v / LIMIT);
  const clipped = (v: number) => Math.max(-LIMIT, Math.min(LIMIT, v));
  return {
    header: { checkpoint, iteration, env_steps: iteration * spec.num_envs * 32, minutes: iteration * 0.02, ...network(spec.policy), gimbal_limit: LIMIT, burn_time: 3.45, gains, centre: MOMENTS.map(() => [0, 0.01]), pid_gains: [0.8, 0.15] },
    arrays: {
      time: [Float32Array.from(MOMENTS), [MOMENTS.length]], tilt: [tilt, [POINTS]], rate: [rate, [POINTS]],
      command: [Float32Array.from(gains.flatMap((sides) => sides.flatMap(([kp, kd]) => law(kp, kd, squashed)))), [MOMENTS.length, 2, POINTS, POINTS]], pid: [Float32Array.from(law(0.8, 0.15, clipped)), [POINTS, POINTS]],
    },
  };
}
