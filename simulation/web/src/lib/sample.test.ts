import { expect, test } from "vitest";
import { column, interpolate, interpolateQuaternion, locate, percentile } from "./sample";

const time = Float64Array.of(0, 1, 1, 3);

test("locate finds the interval and clamps at the ends", () => {
  expect(locate(time, -1)).toEqual({ index: 0, fraction: 0 });
  expect(locate(time, 0.25)).toEqual({ index: 0, fraction: 0.25 });
  expect(locate(time, 1)).toEqual({ index: 2, fraction: 0 }); // after the event
  expect(locate(time, 2)).toEqual({ index: 2, fraction: 0.5 });
  expect(locate(time, 9)).toEqual({ index: 3, fraction: 0 });
  expect(locate([], 1)).toEqual({ index: 0, fraction: 0 });
});

test("interpolate reads rows", () => {
  const data = [0, 0, 10, 20, 30, 40];
  expect(interpolate(data, 2, { index: 0, fraction: 0.5 })).toEqual([5, 10]);
  expect(interpolate(data, 2, { index: 2, fraction: 0 })).toEqual([30, 40]);
  expect(Array.from(column(data, 2, 1))).toEqual([0, 20, 40]);
});

test("quaternions of opposite sign are the same attitude", () => {
  const s = Math.SQRT1_2;
  const q = interpolateQuaternion([0, 0, 0, 1, -s, 0, 0, -s], { index: 0, fraction: 0.5 });
  expect(q[0]).toBeCloseTo(Math.sin(Math.PI / 8), 6); // half of a 90 degree turn about x
  expect(q[3]).toBeCloseTo(Math.cos(Math.PI / 8), 6);
});

test("percentiles lie between the ranks", () => {
  expect(percentile([1, 2, 3, 4], 50)).toBe(2.5);
  expect(percentile([7], 95)).toBe(7);
  expect(percentile([0, 10], 5)).toBeCloseTo(0.5);
});
