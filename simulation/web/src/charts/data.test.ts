import { expect, test } from "vitest";
import { alignPane, histogram, logTickLabels, panesOf, readableStep, tickLabels, toDrawn, valueAt, type LineSeries } from "./data";

const deg = { unit: "rad", display_unit: "deg", display_scale: 180 / Math.PI };
const line = (id: string, y: LineSeries["y"], rest: Partial<LineSeries> = {}): LineSeries => ({ id, label: id, y, ...rest });

test("series are grouped by the unit people see", () => {
  const panes = panesOf([line("tilt", [], { unit: deg }), line("thrust", [], { unit: { unit: "N" } }), line("gimbal", [], { unit: { unit: "deg" } })]);
  expect(panes.map((p) => [p.unit, p.series.map((s) => s.id)])).toEqual([["°", ["tilt", "gimbal"]], ["N", ["thrust"]]]);
});

test("drawn values are in display units with gaps as null", () => {
  expect(Array.from(toDrawn([0, Math.PI], deg))).toEqual([0, 180]);
  expect(toDrawn([1, NaN, null, undefined], undefined)).toEqual([1, null, null, undefined]);
  expect(toDrawn([1, 0, -1], undefined, true)).toEqual([1, null, null]);
  const typed = Float32Array.of(1, 2);
  expect(toDrawn(typed, { unit: "m" })).toBe(typed); // no copy when nothing changes
});

test("series with their own x are merged without inventing gaps", () => {
  const data = alignPane([0, 1, 2], [line("a", [1, 2, 3]), line("b", [5, null], { x: [0.5, 2] })]);
  expect(Array.from(data[0])).toEqual([0, 0.5, 1, 2]);
  expect(data[1]).toEqual([1, undefined, 2, 3]);
  expect(data[2]).toEqual([undefined, 5, undefined, null]);
});

test("a band adds its limits after the line", () => {
  const data = alignPane([0, 1], [line("a", [1, 2], { band: { low: [0, 1], high: [2, 3], label: "" } }), line("b", [7, 8])]);
  expect(data.slice(1).map((c) => Array.from(c as number[]))).toEqual([[1, 2], [0, 1], [2, 3], [7, 8]]);
});

test("valueAt picks the nearest sample and nothing outside the record", () => {
  const s = line("a", [10, 20, 30]);
  expect(valueAt(s, [0, 1, 2], 0.4)).toBe(10);
  expect(valueAt(s, [0, 1, 2], 0.6)).toBe(20);
  expect(valueAt(s, [0, 1, 2], 2.5)).toBe(30);
  expect(valueAt(s, [0, 1, 2], 9)).toBeNull();
  expect(valueAt(line("b", [NaN]), [0], 0)).toBeNull();
  expect(valueAt(line("c", []), [], 0)).toBeNull();
});

test("tick labels have the decimals their spacing needs", () => {
  expect(tickLabels([0, 0.05, 0.1], 0.05)).toEqual(["0", "0.05", "0.10"]);
  expect(tickLabels([0, 0.25, 0.5], 0.25)).toEqual(["0", "0.25", "0.50"]);
  expect(tickLabels([0, 2.5, 5], 2.5)).toEqual(["0", "2.5", "5.0"]);
  expect(tickLabels([0, 250, 500], 250)).toEqual(["0", "250", "500"]);
  expect(tickLabels([0, 5000, 10000], 5000)).toEqual(["0", "5000", "10,000"]);
  expect(tickLabels([100000, 100500], 500)).toEqual(["100.0k", "100.5k"]);
  expect(tickLabels([0, 2e7], 1e7)).toEqual(["0", "20M"]);
  expect(tickLabels([0, 2e-5], 2e-5)).toEqual(["0", "2e-5"]);
  expect(logTickLabels([0.001, 1, null, 1e6])).toEqual(["0.001", "1", "", "1e6"]);
});

test("histogram bins have round edges and hold every value", () => {
  const values = Array.from({ length: 200 }, (_, i) => 400 + 10 * Math.sin(i) + i / 50);
  const { edges, counts } = histogram(values);
  expect(counts.reduce((a, b) => a + b, 0)).toBe(200);
  expect(edges).toHaveLength(counts.length + 1);
  expect(edges[0]!).toBeLessThanOrEqual(Math.min(...values));
  expect(edges.at(-1)!).toBeGreaterThan(Math.max(...values));
  expect(Number.isInteger(edges[1]! - edges[0]!) || (edges[1]! - edges[0]!) % 0.5 === 0).toBe(true);
  expect(histogram([5, 5, 5])).toEqual({ edges: [4.5, 5.5], counts: [3] });
  expect(histogram([20, 20.01]).counts).toEqual([2]);
  expect(histogram([NaN])).toEqual({ edges: [], counts: [] });
  // The quartiles of two groups lie in different ones, so the distance between them says nothing about the groups.
  const groups = histogram(Array.from({ length: 100 }, (_, i) => (i % 2 ? -1.2 : 0.2) + 0.1 * Math.sin(i)));
  expect(groups.counts.length).toBeGreaterThanOrEqual(6);
  expect(groups.counts.filter((count) => count === 0).length).toBeGreaterThanOrEqual(3);
});

test("a stacked series is drawn above the ones below it but read off by itself", () => {
  const top = line("base", [1, null, 3], { above: [10, 20, 30] });
  expect(alignPane([0, 1, 2], [top]).slice(1).map((c) => Array.from(c as number[]))).toEqual([[11, null, 33], [10, 20, 30], [11, null, 33]]);
  expect(valueAt(top, [0, 1, 2], 2)).toBe(3);
});

test("single points say nothing about the space between them", () => {
  const samples = line("panel", [5, 7], { x: [0.1, 0.3], kind: "points" });
  expect(valueAt(samples, [], 0.1)).toBe(5);
  expect(valueAt(samples, [], 0.12)).toBeNull();
  expect(valueAt(line("one", [5], { x: [0.1], kind: "points" }), [], 0.3)).toBeNull();
});

test("values are printed as finely as the chart can show them", () => {
  expect(readableStep([line("a", [0.0001, 1.7])])).toBeCloseTo(0.001);
  expect(readableStep([line("a", [-95, NaN]), line("b", [2])])).toBeCloseTo(0.01);
  expect(readableStep([line("a", [0, 0])])).toBe(0);
});
