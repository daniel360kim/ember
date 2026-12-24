import { expect, test } from "vitest";
import parameters from "../../../../mock/fixtures/parameters.json";
import schemas from "../../../../mock/fixtures/schemas.json";
import type { VehicleSpec } from "../../../api/specs";
import type { JsonSchema, ParameterInfo } from "../../../api/types";
import { compassPoint } from "../../../domain/weather";
import { defaultMission, forVehicle, launchText, problemsOf, suggestedName, variableGroups, withFlights, type Mission } from "./mission";

const schema = (schemas as unknown as Record<string, JsonSchema>).mission!;
const list = parameters as unknown as ParameterInfo[];

function vehicle(name: string, gimbal: boolean, chute = true): VehicleSpec {
  return { name, stages: [{ body: [], parts: chute ? [{ type: "parachute" }] : [], motors: [{ name: "main", gimbal: gimbal ? { limit_deg: 5 } : null }] }] } as unknown as VehicleSpec;
}

const atlas = vehicle("Atlas", true);
const sparrow = vehicle("Sparrow", false);

test("a steered vehicle starts with the controller of the flight computer, straight up from the rod", () => {
  const mission = defaultMission(schema, atlas, 0.95);
  expect(mission.controller).toMatchObject({ type: "pid", kp: 0.8, ki: 0.1, kd: 0.15 });
  expect(mission.estimator.type).toBe("mahony");
  expect(mission.launch).toMatchObject({ mode: "rail", rail_length: 1.8, elevation_deg: 90 });
  expect(mission.environment.turbulence.model).toBe("dryden");
  expect(suggestedName(mission, atlas)).toBe("Atlas, PID 0.8 0.1 0.15, 2.5 m/s from W");
  expect(problemsOf(mission, atlas, { compiler: false })).toEqual([]);
});

test("any other one leans into the wind and has nothing to steer with", () => {
  const mission = defaultMission(schema, sparrow, 2.533);
  expect(mission.controller.type).toBe("none");
  expect(mission.launch).toMatchObject({ rail_length: 5.1, elevation_deg: 85, azimuth_deg: 270 });
  expect(launchText(mission, compassPoint)).toBe("5.1 m rail or rod, 5° towards W");
  expect(suggestedName(mission, sparrow)).toBe("Sparrow, 2.5 m/s from W");
  const steered = defaultMission(schema, atlas, 0.95);
  expect(forVehicle(steered, sparrow).controller.type).toBe("none");
  expect(forVehicle(steered, atlas)).toBe(steered);
});

test("a batch varies what matters to the flight, and keeps what somebody has chosen", () => {
  const batch = withFlights(defaultMission(schema, sparrow, 0.6), 100, sparrow, list);
  expect(batch.flights).toBe(100);
  const varied = Object.keys(batch.dispersions.parameters);
  expect(varied).toContain("thrust_scale");
  expect(varied).toContain("chute_cd_scale");
  expect(varied).not.toContain("gimbal_bias");
  expect(varied).not.toContain("gyro_bias");
  expect(batch.dispersions.parameters.wind_offset).toMatchObject({ low: [-3, -3, 0], high: [3, 3, 0] });
  const own: Mission = { ...batch, flights: 1, dispersions: { enabled: true, parameters: { thrust_scale: { distribution: "uniform", low: 0.9, high: 1.1 } } } };
  expect(withFlights(own, 50, sparrow, list).dispersions).toBe(own.dispersions);
  expect(variableGroups(defaultMission(schema, atlas, 1), atlas)).toContain("sensor");
  expect(variableGroups(defaultMission(schema, vehicle("Bare", true, false), 1), vehicle("Bare", true, false))).not.toContain("recovery");
});

test("says beforehand what the job would refuse", () => {
  const mission = defaultMission(schema, atlas, 0.95);
  const paths = (changes: Partial<Mission>, tools = {}) => problemsOf({ ...mission, ...changes }, atlas, tools).map((p) => p.path);
  expect(paths({ controller: { type: "policy", checkpoint: "" } })).toEqual(["controller.checkpoint"]);
  expect(paths({ controller: { type: "firmware", source: null, kp: 0.8, ki: 0.1, kd: 0.15, policy: null, opens_parachute: true } }, { compiler: false })).toEqual(["controller"]);
  expect(paths({ guidance: { ...mission.guidance, type: "return_to_pad" } })).toEqual(["guidance.type"]);
  const knot = (time: number) => ({ time, tilt_deg: 0, azimuth_deg: 0 });
  expect(paths({ guidance: { ...mission.guidance, type: "attitude_profile", profile: [knot(1), knot(1)] } })).toEqual(["guidance.profile"]);
  expect(paths({ environment: { ...mission.environment, wind: { ...mission.environment.wind, model: "profile" } } })).toEqual(["environment.atmosphere"]);
  // An entry that has just been added to a table has blank fields.
  const gust = { altitude: null as unknown as number, thickness: 30, speed: 5, from_deg: 270 };
  expect(paths({ environment: { ...mission.environment, gusts: [{ ...gust, altitude: 20 }, gust] } })).toEqual(["environment.gusts.1.altitude"]);
  const crossed = { enabled: true, parameters: { wind_offset: { distribution: "uniform" as const, low: [-1, 2, 0], high: [1, 1, 0] } } };
  expect(paths({ dispersions: crossed, flights: 20 })).toEqual(["dispersions.parameters.wind_offset.high"]);
  expect(paths({ dispersions: crossed })).toEqual([]); // one flight is the nominal one
  // None of this concerns a vehicle that cannot be steered.
  expect(problemsOf({ ...mission, controller: { type: "policy", checkpoint: "" } }, sparrow, {})).toEqual([]);
});
