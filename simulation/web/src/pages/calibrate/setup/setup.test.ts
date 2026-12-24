import { expect, test } from "vitest";
import type { CalibrationSpec } from "../../../api/specs";
import type { LogReading } from "../../../api/types";
import { USUAL_NAME } from "../../../domain/Presets";
import type { Setup as FlightSetup } from "../../fly/page";
import { FIRST_SETTINGS } from "../page";
import { configOf, firstDay, logId, problemOf, settingsFrom, suggestedName } from "./setup";

const mission = {
  environment: { site: { elevation: 200 }, wind: { model: "power_law", speed: 2.5, from_deg: 270 }, turbulence: { model: "dryden", intensity: 0.15 }, gusts: [{ speed: 5 }] },
  launch: { mode: "rail", rail_length: 1.8, elevation_deg: 85, azimuth_deg: 270, height: 0 },
};
const flight = (changed: object, name = USUAL_NAME) => ({ mission: { ...mission, ...changed }, origin: { preset: null, name, mission } }) as unknown as FlightSetup;

test("weather that nobody has set is not taken for that of the day", () => {
  const invented = firstDay(flight({}));
  expect([invented.environment.wind.model, invented.launch.elevation_deg, invented.launch.rail_length, invented.environment.site.elevation]).toEqual(["none", 90, 1.8, 200]);
  const set = firstDay(flight({ environment: { ...mission.environment, wind: { ...mission.environment.wind, speed: 4 } } }));
  expect([set.environment.wind.speed, set.launch.elevation_deg]).toEqual([4, 85]);
  expect(firstDay(flight({}, "Windy day")).environment.wind.speed).toBe(2.5);
  for (const day of [invented, set]) expect([day.environment.turbulence.model, day.environment.gusts]).toEqual(["none", []]);
  expect(firstDay(flight({ launch: { ...mission.launch, mode: "free", height: 12 } })).launch).toMatchObject({ mode: "rail", height: 0 });
});

test("a calibration can be set up again from its configuration", () => {
  const day = firstDay(flight({}));
  const settings = { ...FIRST_SETTINGS, how: { columns: { time: "t", altitude: "h" }, scales: { altitude: 0.3048 }, time_offset: 3.7 }, until: 4, strength: 0.5 };
  const config = configOf({ path: "configs/logs/flight 3.csv" }, settings, day, ["thrust_scale"], suggestedName("flight 3.csv"));
  expect(config).toMatchObject({ name: "flight 3", log: "configs/logs/flight 3.csv", window: [0, 4], prior_strength: 0.5, time_offset: 3.7 });
  expect(settingsFrom(config as CalibrationSpec)).toEqual({ ...settings, ...day, parameters: ["thrust_scale"], name: "" });
  expect(settingsFrom(configOf({ path: "x" }, FIRST_SETTINGS, day, [], "") as CalibrationSpec).until).toBeNull();
  expect(logId("/home/me/configs/logs/flight 3.csv")).toBe("flight 3.csv");
});

test("why a calibration cannot start", () => {
  const log = { problem: null } as LogReading;
  expect(problemOf(null, [])).toContain("Open a flight log");
  expect(problemOf({ ...log, problem: { key: "columns", text: "which column is the time?" } }, ["thrust_scale"])).toContain("cannot be read");
  expect(problemOf({ ...log, problem: { key: "launch", text: "no launch found" } }, ["thrust_scale"])).toContain("Set when the rocket left");
  expect(problemOf(log, [])).toContain("Choose something");
  expect(problemOf(log, ["thrust_scale"])).toBeNull();
});
