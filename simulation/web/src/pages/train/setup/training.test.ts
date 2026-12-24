import { expect, test } from "vitest";
import schemas from "../../../../mock/fixtures/schemas.json";
import type { VehicleSpec } from "../../../api/specs";
import type { JsonSchema } from "../../../api/types";
import { ALGORITHM_TYPES, ALGORITHMS } from "./algorithms";
import { adviceOn, problemsOf, stepsPerIteration, suggestedName, totalSteps, usualTraining, withAlgorithm, withTask, type TrainingSetup } from "./training";

const schema = (schemas as unknown as Record<string, JsonSchema>).training!;
const usual = usualTraining(schema);
const paths = (training: TrainingSetup) => problemsOf(training).map((p) => p.path);

test("every algorithm starts with settings that work together, which are all known to the schema", () => {
  for (const type of ALGORITHM_TYPES) {
    const training = withAlgorithm(schema, usual, usual, type);
    expect(training.algorithm.type).toBe(type);
    expect(paths(training)).toEqual([]);
    expect(Object.keys(schema.$defs![ALGORITHMS[type].model]!.properties!)).toEqual(expect.arrayContaining(Object.keys(ALGORITHMS[type].settings)));
  }
});

test("back at the first algorithm or task everything is as it was", () => {
  const own: TrainingSetup = { ...usual, algorithm: { ...usual.algorithm, learning_rate: 0.123 } as TrainingSetup["algorithm"], num_envs: 77 };
  expect(withAlgorithm(schema, withAlgorithm(schema, own, own, "ppo"), own, "bptt")).toEqual(own);
  const landing = withTask(schema, usual, usual, "landing");
  expect(landing.task).toMatchObject({ type: "landing", weights: { drift: 0.02 } });
  expect(withTask(schema, landing, usual, "ascent")).toEqual(usual);
});

test("an evolution strategy for a network that is too large takes the variant that can cope, and is advised to make it linear", () => {
  const training = withAlgorithm(schema, usual, usual, "es");
  expect(training.algorithm).toMatchObject({ variant: "openai" });
  const better = adviceOn(training, 4802)!.apply(training);
  expect(better.policy.type).toBe("linear");
  expect(better.algorithm).toMatchObject({ variant: "cma" });
  expect(adviceOn(better, 16)).toBeNull();
  expect(adviceOn(training, 90)).toBeNull();
});

test("advice on SAC and on landings goes away once it is taken", () => {
  for (const training of [withAlgorithm(schema, usual, usual, "sac"), withTask(schema, usual, usual, "landing")]) {
    const advice = adviceOn(training, 4802)!;
    expect(adviceOn(advice.apply(training), 4802)).toBeNull();
  }
  expect(adviceOn(usual, 4802)).toBeNull();
});

test("says what does not go together, by the place in the form", () => {
  expect(paths(usual)).toEqual([]);
  expect(paths({ ...usual, task: { ...usual.task, initial_tilt_deg: 50 } })).toEqual(["task.initial_tilt_deg"]);
  expect(paths({ ...usual, policy: { ...usual.policy, observations: [], action: "residual" } })).toEqual(["policy.observations", "policy.residual_base"]);
  const search = withAlgorithm(schema, usual, usual, "es");
  expect(paths({ ...search, num_envs: 100 })).toEqual(["num_envs"]);
  const spread = { ...usual.randomization, parameters: { thrust_scale: { distribution: "uniform", low: 1.1, high: 0.9 } } } as TrainingSetup["randomization"];
  expect(paths({ ...usual, randomization: spread })).toEqual(["randomization.parameters.thrust_scale.high"]);
  expect(paths({ ...usual, randomization: { ...spread, enabled: false } })).toEqual([]);
});

test("counts control steps as the algorithms fly them", () => {
  expect(stepsPerIteration(usual, 440)).toBe(256 * 32);
  expect(stepsPerIteration({ ...usual, algorithm: { ...usual.algorithm, horizon: null } as TrainingSetup["algorithm"] }, 440)).toBe(256 * 440);
  // 16 candidates fly 32 episodes each, all at once with 512 rockets, or twice in a row with 256.
  const search = { ...withAlgorithm(schema, usual, usual, "es"), algorithm: { type: "es", population: 16, episodes: 32 } as TrainingSetup["algorithm"] };
  expect(stepsPerIteration(search, 440)).toBe(512 * 440);
  expect(stepsPerIteration({ ...search, num_envs: 256 }, 440)).toBe(512 * 440);
  expect(totalSteps({ ...usual, max_env_steps: 1000 }, 440)).toBe(1000);
});

test("a name says what is trained", () => {
  const vehicle = { name: "Atlas" } as VehicleSpec;
  expect(suggestedName(usual, vehicle)).toBe("Atlas BPTT 64-64");
  expect(suggestedName({ ...withTask(schema, usual, usual, "landing"), policy: { ...usual.policy, type: "linear" } }, vehicle)).toBe("Atlas landing BPTT linear");
});
