import { expect, test } from "vitest";
import schemas from "../../../../mock/fixtures/schemas.json";
import { completeVehicle } from "../../../../mock/vehicles";
import type { LaunchSpec } from "../../../api/specs";
import type { Analysis, JsonSchema } from "../../../api/types";
import { fits, modelShape } from "../../../form/schema";
import { calm, configOf, FIRST_SETTINGS, limitsOf, problemOf, settingsFrom, type Conditions, type StudySettings } from "./settings";
import type { StudyConfig } from "./study";
import { foundAgain, proposedChoice } from "./variables";

const all = schemas as unknown as Record<string, JsonSchema>;
const schema = all.vehicle!;
const vehicle = (gimbal: boolean) =>
  completeVehicle({
    name: "Dart",
    stages: [
      {
        name: "sustainer",
        body: [{ type: "body_tube", name: "tube", length: 0.4, diameter: 0.04 }],
        parts: [{ type: "fin_set", name: "fins", span: 0.06 }, { type: "parachute", name: "chute" }],
        motors: [{ name: "main", motor: "Estes F15", ...(gimbal && { gimbal: { pivot: 0.05 } }) }],
      },
    ],
  });
const passive = vehicle(false);
const analysis = { mass: { total: 0.20689 }, length: 0.6, stability: { loaded: -5.7512 } } as Analysis;
const rail = { mode: "rail" } as LaunchSpec;
const limits = (set: StudySettings["limits"], spec = passive, launch = rail, objective: StudySettings["objective"] = "maximize_apogee") => limitsOf({ limits: set, objective }, spec, analysis, launch, proposedChoice(spec, schema, objective));
const on = (list: ReturnType<typeof limits>) => list.filter((l) => l.on).map((l) => [l.kind.key, l.value]);

test("limits that suit rocket, launch and goal are on at first", () => {
  expect(on(limits({}))).toEqual([["min_stability.low", 1.5], ["rail_exit_speed.low", 15]]);
  expect(on(limits({}, passive, rail, "minimize_drift"))).toContainEqual(["landing_speed.high", 6]);
  expect(on(limits({}, passive, { mode: "free" } as LaunchSpec))).toEqual([["min_stability.low", 1.5]]);
  const steered = limits({}, vehicle(true));
  expect(on(steered)).toEqual([]);
  // A gimbal holds an unstable rocket, but not one that is ever so unstable.
  expect(steered.find((l) => l.kind.key === "min_stability.low")!.value).toBe(-5.75);
  expect(steered.map((l) => l.kind.key)).not.toContain("max_stability.high");
  // Its reserve comes first, and what the study is about needs no limit.
  expect(steered.slice(0, 2).map((l) => l.kind.key)).toEqual(["wind_limit.low", "nozzle_use.high"]);
  expect(limits({}, vehicle(true), rail, "maximize_wind").slice(0, 2).map((l) => l.kind.key)).toEqual(["nozzle_use.high", "apogee.low"]);
  expect(limits({}).map((l) => l.kind.key)).not.toContain("nozzle_use.high");
});

test("what somebody has set stays, the rest follows the proposal", () => {
  const set = limits({ "min_stability.low": { on: false }, "mass.high": { on: true, value: 0.18 } });
  expect(on(set)).toEqual([["rail_exit_speed.low", 15], ["mass.high", 0.18]]);
  expect(set.find((l) => l.kind.key === "length.high")!.value).toBe(0.6);
});

const conditions = { environment: { turbulence: { model: "dryden", intensity: 0.15 }, wind: { model: "power_law", speed: 3 } }, launch: rail } as unknown as Conditions;

test("a study has every field of its specification, and can be set up again from it", () => {
  const settings: StudySettings = { ...FIRST_SETTINGS, objective: "target_apogee", target: 300, limits: { "mass.high": { on: true, value: 0.25 } } };
  const setup = { settings, chosen: proposedChoice(passive, schema, settings.objective), limits: limits(settings.limits), conditions: calm(conditions), suggestion: "Dart, apogee of 300 m" };
  const config = configOf(setup);
  expect(config).toMatchObject({ name: "Dart, apogee of 300 m", target: 300, population: 16, environment: { turbulence: { model: "none" }, wind: { speed: 3 } } });
  expect(config.variables[0]).toEqual({ path: "stages.0.parts.0.span", low: 0.036, high: 0.09 });
  expect(config.constraints).toContainEqual({ metric: "mass", low: null, high: 0.25 });
  const shape = modelShape(all.optimize!, "OptimizationSpec");
  if (shape.kind !== "object") throw new Error("the specification is an object");
  for (const name of ["name", "variables", "constraints", "objective", "target", "population", "iterations"] as const) expect(fits(shape.fields.find((f) => f.name === name)!.shape, config[name]), name).toBe(true);

  const again = settingsFrom({ ...config, vehicle: passive, seed: 0 } as StudyConfig, schema);
  expect(foundAgain(passive, schema, again.choices!)).toEqual(setup.chosen);
  expect(on(limits(again.limits))).toEqual(on(setup.limits));
  expect(again).toMatchObject({ objective: "target_apogee", target: 300, conditions: setup.conditions });
  expect(configOf({ ...setup, settings: { ...settings, objective: "minimize_mass" } }).target).toBeNull();
});

test("why a study cannot start", () => {
  const chosen = proposedChoice(passive, schema, "maximize_apogee");
  const problem = (settings: Partial<StudySettings>, changes: Partial<Parameters<typeof problemOf>[1]> = {}) => problemOf(passive, { settings: { ...FIRST_SETTINGS, ...settings }, chosen, limits: limits(settings.limits ?? {}), ...changes });
  expect(problem({})).toBeNull();
  expect(problem({}, { chosen: [] })).toContain("Tick at least one");
  expect(problem({ objective: "target_apogee" })).toContain("Say which apogee");
  expect(problem({ limits: { "min_stability.low": { on: true, value: null } } })).toContain("how much stability");
  expect(problem({}, { chosen: [{ ...chosen[0]!, low: 0.1, high: 0.05 }] })).toContain("lower bound");
  expect(problemOf(completeVehicle({ name: "x", stages: [{ name: "a", body: [], motors: [] }] }), { settings: FIRST_SETTINGS, chosen, limits: [] })).toContain("no motor");
});
