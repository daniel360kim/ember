import { expect, test } from "vitest";
import { centredScale, plainScale, roundUp, scaleFor } from "./scales";

test("ends are round numbers", () => {
  expect([0.031, 0.21, 0.5, 7.2, 101].map(roundUp)).toEqual([0.04, 0.24, 0.5, 8, 120]);
  expect(roundUp(0)).toBe(0);
});

test("a scale about the undisturbed value ignores a hot spot and never collapses", () => {
  const values = [...Array.from({ length: 200 }, (_, i) => 0.1 * Math.sin(i)), 1];
  expect(centredScale(values, 0, 0.02)).toEqual({ map: "diverging", min: -0.1, max: 0.1 });
  expect(centredScale([1, 1, 1, NaN], 1, 0.02)).toEqual({ map: "diverging", min: 0.98, max: 1.02 });
  expect(scaleFor("cp", [])).toEqual({ map: "diverging", min: -0.02, max: 0.02 });
});

test("a scale from low to high covers the values in four round steps", () => {
  expect(plainScale([0.62, 0.8, 1.21])).toEqual({ map: "sequential", min: 0.6, max: 1.4 });
  expect(plainScale([0, 0.35])).toEqual({ map: "sequential", min: 0, max: 0.4 });
  const { min, max } = plainScale([0.3, 0.3]);
  expect(min).toBeLessThanOrEqual(0.3);
  expect(max).toBeGreaterThan(min);
  expect(plainScale([NaN])).toEqual({ map: "sequential", min: 0, max: 1 });
});
