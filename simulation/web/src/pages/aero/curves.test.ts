import { expect, test } from "vitest";
import type { AeroSample, Analysis } from "../../api/types";
import { DEG, distinct, endFor, MACH_ENDS, pointSeries, readCurve, samplesAtAngle, samplesAtMach, snap, sweep, topMach } from "./curves";

const sample = (mach: number, alphaDeg: number, rest: Partial<AeroSample> = {}): AeroSample => ({
  mach, alpha: alphaDeg / DEG, phi: 0, ca: 0.4, cn: alphaDeg, cm: 0, cy: 0, cl: 0, cn_alpha: alphaDeg ? 2 : null, cp: alphaDeg ? 0.5 : null, reynolds: null, altitude: 0, power_on: false, source: "panel", viscous: false, ...rest,
});

test("the Mach number a vehicle gets to", () => {
  const f15 = { mass: { total: 0.771, dry: 0.711, propellant: 0.06 }, motors: [{ count: 1, impulse: 49, burn_time: 3.45 }] } as unknown as Analysis;
  expect(topMach(f15)).toBe(0.1);
  expect(topMach({ ...f15, motors: [] })).toBe(0.05);
  expect(endFor(MACH_ENDS, 0.1)).toBe(0.3);
  expect(endFor(MACH_ENDS, 0.9)).toBe(1.5);
  expect(endFor(MACH_ENDS, 9)).toBe(5);
});

test("a sweep has a point at every sample and none next to it", () => {
  expect(sweep(0, 1, 5, [0.26, 3])).toEqual([0, 0.26, 0.5, 0.75, 1]);
  expect(distinct([4 / DEG, 2 / DEG].map((a) => a * DEG))).toEqual([2, 4]);
});

test("a click lands on the nearest sample, or on a round number away from them", () => {
  const samples = [0, 2, 4, 12];
  expect(snap(3.1, 1, samples, 180)).toBe(4);
  expect(snap(3.1, 1, samples, 20)).toBe(3);
  expect(snap(3.8, 1, samples, 20)).toBe(4);
  expect(snap(0.4512, 0.01, [], 0.6)).toBe(0.45);
});

test("values are read off a curve between its points, not beyond it or across a gap", () => {
  expect(readCurve([0.1, 0.2, 0.3], [1, 3, null], 0.15)).toBeCloseTo(2);
  expect(readCurve([0.1, 0.2, 0.3], [1, 3, null], 0.2)).toBe(3);
  expect(readCurve([0.1, 0.2, 0.3], [1, 3, null], 0.25)).toBeNull();
  expect(readCurve([0.1, 0.2], [1, 3], 0.05)).toBeNull();
  expect(readCurve([0.1, 0.2], [1, 3], 0.1)).toBe(1);
  expect(readCurve([0.1, 0.2], [1, 3], 0.4)).toBeNull();
  expect(readCurve([], [], 1)).toBeNull();
});

test("samples are compared at their own angle, except for the axial force of small angles", () => {
  const samples = [sample(0.1, 0), sample(0.1, 4), sample(0.3, 4), sample(0.3, 12)];
  expect(samplesAtAngle(samples, 4, "cp").map((s) => s.mach)).toEqual([0.1, 0.3]);
  expect(samplesAtAngle(samples, 2, "cp")).toEqual([]);
  expect(samplesAtAngle(samples, 0, "cp")).toEqual([]); // no centre of pressure at zero incidence
  expect(samplesAtAngle(samples, 0, "ca")).toEqual([samples[0], samples[2]]); // the nearest angle of each Mach number
  expect(samplesAtAngle(samples, 12, "ca")).toEqual([samples[3]]);
  expect(samplesAtAngle(samples, 8, "ca")).toEqual([]);
  expect(samplesAtAngle([sample(0.1, 0, { ca: null })], 0, "ca")).toEqual([]);
  expect(samplesAtMach(samples, 0.3, "cn").map((s) => s.cn)).toEqual([4, 12]);
});

test("roll angles and a burning motor are told apart within the colour of their source", () => {
  const samples = [sample(0.3, 8), sample(0.3, 4), sample(0.3, 4, { phi: Math.PI / 4 }), sample(0.3, 4, { power_on: true })];
  const series = pointSeries([{ id: "a", name: "sweep", color: "#123456", samples }], (s) => [...s], (s) => s.alpha * DEG, "cn", {});
  expect(series.map((s) => s.label)).toEqual(["sweep, roll 0°", "sweep, roll 45°", "sweep, roll 0°, motor burning"]);
  expect(series[0]).toMatchObject({ kind: "points", color: "#123456", x: [4, 8], y: [4, 8] });
  expect(pointSeries([{ id: "a", name: "sweep", color: "", samples: [sample(0.3, 8)] }], (s) => [...s], (s) => s.mach, "cp", {})[0]!.label).toBe("sweep");
});
