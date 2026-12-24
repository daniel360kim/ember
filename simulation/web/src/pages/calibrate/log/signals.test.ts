import { expect, test } from "vitest";
import type { LogSignal } from "../../../api/types";
import { extentOf, peaksOf, signalCharts } from "./signals";

const signal = (value: (number | null)[], time = value.map((_, i) => 10 + i)): LogSignal => ({ label: "", unit: "m", display_unit: "", display_scale: 1, group: "", source: "", rate: 1, noise: 0, time, value });

test("charts count from the liftoff and leave out what is not there", () => {
  const charts = signalCharts({ signals: { altitude: signal([0, 0, 50]), "omega.z": signal([0, 1, 2]) }, liftoff: { time: 11, uncertainty: 0, method: "" } });
  expect(charts.map((c) => c.id)).toEqual(["height", "rates"]);
  expect(Array.from(charts[0]!.series[0]!.x!)).toEqual([-1, 0, 1]);
});

test("a log without a launch is shown by its own clock", () => {
  const log = { signals: { altitude: signal([0, 0.1, 0]), "specific_force.z": signal([1, 1], [9, 11]) }, liftoff: null };
  expect(Array.from(signalCharts(log)[0]!.series[0]!.x!)).toEqual([10, 11, 12]);
  expect(extentOf(log)).toEqual([9, 12]);
  expect(extentOf({ signals: {}, liftoff: null })).toEqual([0, 0]);
});

test("the attitude is shown as the tilt that it means", () => {
  const half = Math.PI / 12; // half of 30 degrees about body x
  const charts = signalCharts({ signals: { "quaternion.x": signal([0, Math.sin(half)]), "quaternion.y": signal([0, 0]) }, liftoff: null });
  expect(charts.map((c) => c.id)).toEqual(["tilt"]);
  expect(charts[0]!.series[0]!.y[1]).toBeCloseTo(Math.PI / 6, 9);
});

test("peaks are those of the climb, not of the landing", () => {
  const log = { signals: { altitude: signal([0, 80, 100, 40]), "specific_force.z": signal([9.8, 60, null, 300]) }, apogee: 12, liftoff: null };
  expect(peaksOf(log)).toEqual({ height: 100, force: 60 });
  expect(extentOf(log)[1]).toBe(13);
});
