import { expect, test } from "vitest";
import list from "../../mock/fixtures/parameters.json";
import type { ParameterInfo } from "../api/types";
import { between, correctionsIn, correctionText, fixed, parametersFor, usualDispersions, variedIn } from "./parameters";

const registry = list as unknown as ParameterInfo[];

test("what varies as usual depends on the rocket, in round numbers of the unit people see", () => {
  const known = parametersFor(registry, { spreads: { cp_shift: [-0.0527, 0.0527] } });
  const { parameters } = usualDispersions(known, ["motor", "aero", "air"]);
  expect(parameters.cp_shift).toEqual(between(-0.053, 0.053));
  expect(parameters.thrust_scale).toMatchObject({ low: 0.95, high: 1.05 });
  expect(parameters.wind_offset).toMatchObject({ low: [-3, -3, 0], high: [3, 3, 0] });
  expect(parameters.gimbal_bias).toBeUndefined();
});

test("what holds for every flight is told as a difference", () => {
  const text = (name: string, value: number | number[]) => correctionText(registry.find((p) => p.name === name)!, value);
  expect(text("thrust_scale", 0.965)).toBe("Total impulse -3.5 %");
  expect(text("gimbal_bias", [0.0056, -0.0019])).toBe("Gimbal zero x +0.32°, y -0.11°");
  expect(text("gimbal_gain", [1, 0.9])).toBe("Gimbal travel y -10 %");
  expect(text("wind_offset", [1, -0.8, 0])).toBe("Extra wind east +1 m/s, north -0.8 m/s");
  expect(text("ca_scale", 1)).toBe("Drag as usual");
});

test("the nominal flight has what is fixed, and what others vary around, but no other spread", () => {
  const dispersions = { thrust_scale: fixed(0.95), ca_scale: between(0.9, 1.1), burn_time_scale: { ...between(1.01, 1.05), nominal: 1.03 } };
  expect(correctionsIn({ enabled: true, parameters: dispersions })).toEqual({ enabled: true, parameters: { thrust_scale: fixed(0.95), burn_time_scale: fixed(1.03) } });
  expect(correctionsIn({ enabled: false, parameters: dispersions }).parameters).toEqual({});
  expect(variedIn({ enabled: true, parameters: dispersions })).toEqual(["ca_scale", "burn_time_scale"]);
  expect(variedIn({ enabled: false, parameters: dispersions })).toEqual([]);
});
