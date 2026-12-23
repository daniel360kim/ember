import { expect, test } from "vitest";
import schemas from "../../../../mock/fixtures/schemas.json";
import type { Grain, GrainMotor } from "../../../api/specs";
import type { GrainSection, JsonSchema, MotorCurve } from "../../../api/types";
import { depthAt, piecesAt, raster, webOf } from "./burn";
import { GRAIN_PARAMETERS, reshaped, startingGrain, withAnother } from "./grain";

const schema = schemas.vehicle as unknown as JsonSchema;
const F15 = { diameter: 0.029, length: 0.114 } as MotorCurve;
const motor = startingGrain(schema, F15, null);

/** A round port of 6 mm in a 24 mm grain. */
const N = 41;
const section: GrainSection = {
  diameter: 0.024,
  depth: Array.from({ length: N }, (_, i) => Array.from({ length: N }, (_, j) => 0.024 * Math.hypot(j / (N - 1) - 0.5, i / (N - 1) - 0.5) - 0.003)),
};

test("grains are stacked in the middle of the case and burn away from their open ends", () => {
  const stack: GrainMotor = { ...motor, case_length: 0.1, grain_spacing: 0.002, grains: [{ ...motor.grains[0]!, length: 0.03, count: 2 }, { ...motor.grains[0]!, length: 0.02, count: 1, inhibited_ends: 1 }] };
  const whole = piecesAt(stack, 0);
  expect(whole.map((p) => p.kind)).toEqual([0, 0, 1]);
  expect(whole[0]!.fore).toBeCloseTo(0.092);
  expect(whole[2]!.aft).toBeCloseTo(0.008);
  const burned = piecesAt(stack, 0.004);
  expect(burned[0]!.fore - burned[0]!.aft).toBeCloseTo(0.022);
  expect(burned[2]!.fore).toBeCloseTo(whole[2]!.fore); // that end is inhibited
  expect(piecesAt(stack, 0.02)[0]).toMatchObject({ kind: 0, fore: expect.closeTo(piecesAt(stack, 0.02)[0]!.aft) });
});

test("the picture of a section is the field of the server, right way up", () => {
  expect(webOf(section)).toBeCloseTo(0.009, 3);
  const picture = raster(section, 60);
  expect(picture[0]).toBeNaN(); // a corner lies outside the grain
  expect(picture[30 * 60 + 30]).toBeLessThan(-0.0025);
  expect(picture[30 * 60 + 58]).toBeCloseTo(0.0085, 3);
  const slanted = { diameter: 1, depth: [[0, 0], [1, 1]] }; // grows with y
  expect(raster(slanted, 10)[1 * 10 + 5]).toBeGreaterThan(raster(slanted, 10)[8 * 10 + 5]!);
  expect(depthAt({ time: [0, 1, 2], burned_depth: [0, 0.002, 0.006] }, 1.5)).toBeCloseTo(0.004);
});

test("a new motor has the size of the old one, and every port shape its dimensions", () => {
  expect(motor).toMatchObject({ kind: "grain", case_diameter: 0.029, case_length: 0.114 });
  const [grain] = motor.grains;
  expect(grain!.count * grain!.length).toBeLessThan(0.114);
  expect(grain!.outer_diameter).toBeLessThan(0.029);
  expect(motor.nozzle.throat_diameter).toBeLessThan(grain!.core_diameter);
  for (const geometry of Object.keys(GRAIN_PARAMETERS) as (keyof typeof GRAIN_PARAMETERS)[]) {
    const next = reshaped({ ...grain!, geometry });
    expect(Object.keys(next.params)).toEqual(Object.keys(GRAIN_PARAMETERS[geometry]));
    expect(Object.values(next.params).every((v) => v > 0)).toBe(true);
  }
  expect(reshaped({ ...grain!, geometry: "endburner" })).toMatchObject({ core_diameter: 0, count: 1 });
});

test("another kind of grain still fits into the case", () => {
  const [grain] = motor.grains;
  const long = (grains: readonly Grain[]) => grains.reduce((sum, g) => sum + g.count * g.length, 0) + 0.002 * (grains.reduce((sum, g) => sum + g.count, 0) - 1);
  let grains = [{ ...grain!, count: 2 }];
  const full = long(grains);
  for (const kinds of [2, 3, 4]) {
    grains = withAnother(grains, 0.002);
    expect(grains).toHaveLength(kinds);
    expect(long(grains)).toBeLessThanOrEqual(full + 1e-9);
  }
});
