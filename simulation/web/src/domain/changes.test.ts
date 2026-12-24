import { expect, test } from "vitest";
import schemas from "../../mock/fixtures/schemas.json";
import type { MissionSpec, TrainingSpec } from "../api/specs";
import type { JsonSchema } from "../api/types";
import { emptyValue, modelShape, shapeOf } from "../form/schema";
import { setIn } from "../lib/path";
import { changesBetween, changesText } from "./changes";
import { byHand, withWeather } from "./weather";

const schema = (schemas as unknown as Record<string, JsonSchema>).mission!;
const empty = emptyValue(shapeOf(schema)) as MissionSpec;
const base = {
  ...empty,
  environment: { ...empty.environment, wind: { ...empty.environment.wind, model: "power_law", speed: 2 } },
  controller: { type: "pid", kp: 0.8, ki: 0.1, kd: 0.15, integral_limit_deg: 2, schedule: "none" },
} as MissionSpec;
const change = (path: string, value: unknown) => setIn(base, path.split("."), value);
const text = (after: MissionSpec) => changesText(changesBetween(schema, base, after));

test("says what is different, with units", () => {
  expect(text(base)).toBe("");
  expect(text(change("controller.kp", 1.2))).toBe("Kp 1.2");
  expect(text(change("environment.wind.speed", 4))).toBe("wind 4 m/s");
  expect(text(change("launch.azimuth_deg", 270))).toBe("launch towards 270°");
  expect(text(change("controller.schedule", "authority"))).toBe("gains following the thrust");
  expect(text(change("environment.gravity", "constant"))).toBe("gravity constant");
  expect(text({ ...change("controller.kp", 1.2), name: "other" })).toBe("Kp 1.2");
});

test("another controller is one change, not one for each of its settings", () => {
  const lqr = { ...base, controller: { type: "lqr", tilt_max_deg: 2 } } as unknown as MissionSpec;
  expect(changesBetween(schema, base, lqr)).toEqual([{ path: "controller.type", name: "controller", before: "PID", after: "LQR" }]);
});

test("whole tables count once, and long lists are cut", () => {
  expect(text(change("environment.gusts", [{ altitude: 100, thickness: 20, speed: 8, from_deg: 270 }]))).toBe("other gusts");
  const many = { ...change("environment.wind.speed", 4), flights: 9, seed: 3, launch: { ...base.launch, height: 0.2, rail_length: 2 } };
  expect(text(many)).toBe("wind 4 m/s, guide 2 m, tail above ground 0.2 m, 2 more");
});

test("weather that was loaded is one change, and so is still air", () => {
  const { environment } = base;
  const levels = [0, 1000].map((altitude) => ({ altitude, pressure: 1e5, temperature: 280, relative_humidity: 0, wind_east: 5, wind_north: 0, wind_up: 0 }));
  const loaded = withWeather({ ...environment, datetime: "2026-07-01T10:00" }, { ...environment.atmosphere, profile: levels, source: "Open-Meteo forecast" });
  expect(text({ ...base, environment: loaded })).toBe("weather from a forecast");
  expect(text({ ...base, environment: withWeather(environment, { ...environment.atmosphere, profile: levels, source: "YMMQ" }) })).toBe("weather from a sounding");
  // The levels stay in the document when somebody goes back to setting the wind by hand.
  expect(text({ ...base, environment: { ...byHand(loaded), wind: { ...environment.wind, model: "constant", speed: 5 } } })).toBe("wind profile uniform, wind 5 m/s");
  expect(text({ ...base, environment: { ...environment, wind: { ...environment.wind, model: "none", speed: 0 } } })).toBe("wind profile none");
  expect(environment.turbulence.model).toBe("none");
  expect(text({ ...base, environment: { ...environment, turbulence: { ...environment.turbulence, model: "dryden", intensity: 0.1 } } })).toBe("turbulence 10 %");
});

test("another place is one change", () => {
  const { environment } = base;
  expect(text(change("environment.site.elevation", 212))).toBe("site elevation 212 m");
  expect(text({ ...base, environment: { ...environment, site: { ...environment.site, name: "field", latitude_deg: 41.8, elevation: 212 } } })).toBe("other site");
});

test("the controller comes before the weather, whatever the order of the schema", () => {
  expect(text({ ...change("environment.wind.speed", 4), controller: { ...base.controller, kd: 0.2 } } as MissionSpec)).toBe("Kd 0.2 s, wind 4 m/s");
});

test("names parts of the vehicle", () => {
  const rocket = (length: number) => ({ ...base, vehicle: { stages: [{ body: [{ name: "Airframe", length }] }] } });
  expect(changesBetween(schema, rocket(0.8), rocket(0.7))).toEqual([{ path: "vehicle.stages.0.body.0.length", name: "Airframe: length", before: "0.8", after: "0.7" }]);
});

test("trainings: the algorithm first, then the network, and lists of layers as one word", () => {
  const training = (schemas as unknown as Record<string, JsonSchema>).training!;
  const usual = emptyValue(shapeOf(training)) as TrainingSpec;
  const against = (after: Partial<TrainingSpec>) => changesText(changesBetween(training, usual, { ...usual, ...after }), 5);
  expect(against({ algorithm: { type: "ppo", learning_rate: 1e-3 } as TrainingSpec["algorithm"], num_envs: 64 })).toBe("algorithm PPO, rockets 64");
  expect(against({ policy: { ...usual.policy, type: "gru", hidden: [32, 16], observations: ["attitude_error"] } })).toBe("network GRU, hidden layers 32-16, other observations");
  expect(against({ policy: { ...usual.policy, history: 3 }, task: { ...usual.task, initial_rate_deg_s: 20 } as TrainingSpec["task"] })).toBe("steps seen 3, initial rate 20 °/s");
  expect(against({ randomization: { enabled: true, parameters: {} }, init_from: "20260101-shac" })).toBe("other spreads, other first policy");
  // Another task is one change, whatever its settings are made of.
  expect(against({ task: emptyValue(modelShape(training, "LandingTask")) as TrainingSpec["task"] })).toBe("task landing");
});
