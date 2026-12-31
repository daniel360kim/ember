import { expect, test } from "vitest";
import { rangeOf } from "./chartview";
import { thin } from "./thin";

test("a thinned line keeps every peak, every gap and the newest value", () => {
  const n = 180_000;
  const t = Float64Array.from({ length: n }, (_, i) => i / 50);
  const v = Float32Array.from({ length: n }, (_, i) => Math.sin(i / 300));
  v[77_777] = 9;
  v[100_000] = NaN;
  const line = thin(t, [v], 0, n / 50, 800);
  expect(line.t.length).toBeLessThan(5000);
  expect(Math.max(...Array.from(line.columns[0]!).filter((y) => !Number.isNaN(y)))).toBe(9);
  expect(Array.from(line.columns[0]!).some(Number.isNaN)).toBe(true);
  expect(line.t[line.t.length - 1]).toBe(t[n - 1]);
  for (let i = 1; i < line.t.length; i++) expect(line.t[i]! > line.t[i - 1]!).toBe(true);
});

test("a thinned line does not flicker while rows are added", () => {
  const t = Float64Array.from({ length: 60_000 }, (_, i) => i / 50);
  const v = Float32Array.from(t, (x) => Math.sin(x) + Math.sin(17 * x));
  const a = thin(t.subarray(0, 50_000), [v], 0, 1000, 500);
  const b = thin(t.subarray(0, 50_007), [v], 0.14, 1000.14, 500);
  const middle = (line: typeof a) => Array.from(line.t).filter((x) => x > 100 && x < 900);
  expect(middle(b)).toEqual(middle(a));
});

test("a short line is passed on as it is", () => {
  const t = Float64Array.of(0, 1, 2, 3, 4, 5);
  expect([...(thin(t, [t], 1.5, 3.5, 100).t as Float64Array)]).toEqual([1, 2, 3, 4]);
  expect(thin([], [], 0, 1, 100).t).toHaveLength(0);
});

test("which times a chart shows", () => {
  expect(rangeOf({ window: 30, held: null }, null, 0, 100)).toEqual([70, 100]);
  expect(rangeOf({ window: 30, held: null }, null, 0, 10)).toEqual([0, 30]);
  expect(rangeOf({ window: 30, held: 50 }, null, 0, 100)).toEqual([20, 50]);
  expect(rangeOf({ window: null, held: null }, null, 0, 100)).toEqual([0, 100]);
  expect(rangeOf({ window: 30, held: null }, [4, 5], 0, 100)).toEqual([4, 5]);
});
