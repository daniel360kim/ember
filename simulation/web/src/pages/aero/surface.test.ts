import { expect, test } from "vitest";
import { quantile, smoothCorners } from "./surface";

/** Two flat squares that share an edge at x = 1; the second one is folded up by an angle. */
function fold(degrees: number) {
  const [c, s] = [Math.cos((degrees * Math.PI) / 180), Math.sin((degrees * Math.PI) / 180)];
  return {
    vertices: Float32Array.from([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1 + c, 0, s, 1 + c, 1, s]),
    faces: Uint32Array.from([0, 1, 2, 0, 2, 3, 1, 4, 5, 1, 5, 2]),
    cp: Float32Array.from([1, 1, 3, 3]),
  };
}

test("pressure is smooth across a gentle bend and jumps at an edge", () => {
  const gentle = smoothCorners(fold(10));
  expect(gentle.values[1]).toBeCloseTo(7 / 3); // vertex 1 belongs to one face of the first square and both of the second
  expect(gentle.values[3]).toBeCloseTo(1); // vertex 0, away from the bend
  const sharp = smoothCorners(fold(80));
  expect(Array.from(sharp.values)).toEqual([1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3]);
  expect(sharp.normals[5]).toBeCloseTo(1); // the flat square keeps its own normal at the edge
});

test("a face without a value does not blank its neighbours", () => {
  const surface = fold(0);
  surface.cp[1] = NaN;
  const { values } = smoothCorners(surface);
  expect(values[0]).toBeCloseTo(1);
  expect(Number.isNaN(values[5]!)).toBe(true); // vertex 3 touches only the face without a value
  expect(smoothCorners({ ...surface, cp: null }).values.every(Number.isNaN)).toBe(true);
});

test("a quantile counts by weight and skips what is not known", () => {
  expect(quantile([3, NaN, 1, 2], 0.5)).toBe(2);
  expect(quantile([1, 100], 0.9, [99, 1])).toBe(1);
  expect(quantile([], 0.5)).toBeNaN();
  expect(Array.from(smoothCorners(fold(80)).areas)).toEqual([0.5, 0.5, expect.closeTo(0.5), expect.closeTo(0.5)]);
});
