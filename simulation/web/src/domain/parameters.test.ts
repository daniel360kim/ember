import { expect, test } from "vitest";
import list from "../../mock/fixtures/parameters.json";
import type { ParameterInfo } from "../api/types";
import { correctionsIn, correctionText, parametersFor, usualDispersions } from "./parameters";

const registry = list as unknown as ParameterInfo[];

test("what varies as usual depends on the rocket, in round numbers of the unit people see", () => {
  const known = parametersFor(registry, { spreads: { cp_shift: [-0.0527, 0.0527] } });
  const { parameters } = usualDispersions(known, ["motor", "aero", "air"]);
  expect(parameters.cp_shift).toEqual({ distribution: "uniform", low: -0.053, high: 0.053 });
  expect(parameters.thrust_scale).toMatchObject({ low: 0.95, high: 1.05 });
  expect(parameters.wind_offset).toMatchObject({ low: [-3, -3, 0], high: [3, 3, 0] });
  expect(parameters.gimbal_bias).toBeUndefined();
});

test("what holds for every flight is told as a difference", () => {
  const text = (name: string, low: number | number[]) => correctionText(registry.find((p) => p.name === name)!, { distribution: "fixed", low, high: null });
  expect(text("thrust_scale", 0.965)).toBe("Thrust -3.5 %");
  expect(text("gimbal_bias", [0.0056, -0.0019])).toBe("Gimbal zero x +0.32°, y -0.11°");
  expect(text("gimbal_gain", [1, 0.9])).toBe("Gimbal travel y -10 %");
  expect(text("wind_offset", [1, -0.8, 0])).toBe("Extra wind east +1 m/s, north -0.8 m/s");
  expect(text("ca_scale", 1)).toBe("Drag as usual");
});

test("of the dispersions, only fixed values matter to the nominal flight", () => {
  const [fixed, spread] = [{ distribution: "fixed" as const, low: 0.95, high: null }, { distribution: "uniform" as const, low: 0.9, high: 1.1 }];
  expect(correctionsIn({ enabled: true, parameters: { thrust_scale: fixed, ca_scale: spread } })).toEqual({ enabled: true, parameters: { thrust_scale: fixed } });
  expect(correctionsIn({ enabled: false, parameters: { thrust_scale: fixed } }).parameters).toEqual({});
});
