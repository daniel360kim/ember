import { expect, test } from "vitest";
import schemas from "../../../../mock/fixtures/schemas.json";
import type { EnvironmentSpec, ProfileLevel } from "../../../api/specs";
import type { AtmosphereProfile, JsonSchema } from "../../../api/types";
import { emptyValue, modelShape } from "../../../form/schema";
import { airAt, azimuthOf, byHand, compassPoint, groundMismatch, sourceOf, topFor, weatherText, withWeather } from "./weather";

const environment = emptyValue(modelShape((schemas as unknown as Record<string, JsonSchema>).mission!, "EnvironmentSpec")) as EnvironmentSpec;
const level = (altitude: number, wind_east: number, wind_north: number): ProfileLevel => ({ altitude, wind_east, wind_north, wind_up: 0, pressure: 9e4, temperature: 280, relative_humidity: 0 });
const forecast = { ...environment.atmosphere, model: "profile" as const, profile: [level(1610, 3, 0), level(3000, 12, 5)], source: "Open-Meteo best_match, 40 N 105 W" };

test("compass directions", () => {
  expect([0, 11, 12, 270, 359, -90, 450].map(compassPoint)).toEqual(["N", "N", "NNE", "W", "N", "W", "E"]);
  expect(azimuthOf(1, 0)).toBeCloseTo(90);
  expect(azimuthOf(-1, 0)).toBeCloseTo(270);
});

test("the weather in a line", () => {
  expect(weatherText(environment)).toBe("Still air");
  const windy = { ...environment, wind: { ...environment.wind, model: "constant" as const, speed: 4, from_deg: 225 }, turbulence: { ...environment.turbulence, model: "dryden" as const, intensity: 0.15 } };
  expect(weatherText(windy)).toBe("4 m/s from SW, 15 % turbulence");
  expect(weatherText(withWeather(windy, forecast))).toBe("Forecast, 15 % turbulence");
});

test("an imported profile brings its wind and leaves it behind", () => {
  const flown = withWeather(environment, forecast);
  expect(sourceOf(flown)).toBe("forecast");
  expect(sourceOf(withWeather(environment, { ...forecast, source: "KDEN.csv" }))).toBe("sounding");
  const hand = byHand(flown);
  expect(sourceOf(hand)).toBe("hand");
  expect(hand.wind).toMatchObject({ model: "power_law", speed: 3, from_deg: 270, reference_height: 10 });
  expect(hand.atmosphere.profile).toHaveLength(2); // to come back to
  expect(byHand(environment)).toBe(environment);
});

test("notices air from another height than the site", () => {
  const flown = withWeather(environment, forecast);
  expect(groundMismatch(flown)).toBe(1600);
  expect(groundMismatch({ ...flown, site: { ...flown.site, elevation: 1600 } })).toBeNull();
  expect(groundMismatch(environment)).toBeNull();
});

test("reads a profile at any height", () => {
  const profile: AtmosphereProfile = {
    altitude: [200, 210, 300], temperature: [290, 289, 280], pressure: [1, 1, 1], density: [1.2, 1.19, 1.1], sound_speed: [340, 340, 340], wind_east: [0, 2, 4], wind_north: [0, 0, 0], sigma: [0, 1, 1],
  };
  expect(airAt(profile, 0)).toMatchObject({ wind: 0, density: 1.2 });
  expect(airAt(profile, 55)).toMatchObject({ wind: 3, from: 270, sigma: 1, temperature: 284.5 });
  expect(airAt(profile, 5000).wind).toBe(4);
  expect([95, 600, 3400, 50_000].map(topFor)).toEqual([200, 1000, 5000, 10_000]);
});
