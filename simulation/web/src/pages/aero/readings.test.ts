import { expect, test } from "vitest";
import type { AeroResult, AeroSample } from "../../api/types";
import { alignPane } from "../../charts/data";
import { DEG } from "./curves";
import { angleCharts, machCharts, readingPoint } from "./readings";

const sample = (mach: number, alphaDeg: number): AeroSample => ({
  mach, alpha: alphaDeg / DEG, phi: 0, ca: null, cn: 0.1 * alphaDeg, cm: 0, cy: 0, cl: 0, cn_alpha: alphaDeg ? 2 : null, cp: alphaDeg ? 0.5 : null, reynolds: null, altitude: 0, power_on: false, source: "panel", viscous: false,
});
const NOTHING = { mach: null, alphaDeg: null, machEnd: null, alphaEnd: null };

test("without samples the charts show the speeds of the vehicle and every angle", () => {
  expect(readingPoint(NOTHING, 0.1, [])).toEqual({ mach: 0.1, alphaDeg: 0, machEnd: 0.3, alphaEnd: 180 });
});

test("with samples they are read where samples are", () => {
  const samples = [sample(0.3, 0), sample(0.3, 2), sample(0.3, 8), sample(0.6, 2)];
  expect(readingPoint(NOTHING, 0.25, samples)).toEqual({ mach: 0.3, alphaDeg: 2, machEnd: 1, alphaEnd: 20 });
  expect(readingPoint({ ...NOTHING, mach: 0.5, alphaEnd: 90 }, 0.25, samples)).toMatchObject({ mach: 0.5, alphaEnd: 90 });
  expect(readingPoint({ ...NOTHING, mach: 0.9, machEnd: 0.3 }, 0.25, []).machEnd).toBe(1.5); // an axis has to reach the point
  expect(readingPoint(NOTHING, 0.25, [sample(0.3, 0), sample(0.3, 60)])).toMatchObject({ alphaDeg: 0, alphaEnd: 90 }); // 60 degrees is no small angle
});

const result = (mach: number[], alpha: number[], scale = 1): AeroResult => {
  const grid = (value: number) => mach.map(() => alpha.map(() => value * scale));
  return {
    mach, alpha_deg: alpha, warnings: [], air: {} as AeroResult["air"],
    series: { ca: grid(0.6), cn: grid(0.2), cm: grid(1), cp: grid(0.7), cn_alpha: grid(2), ca_friction: grid(0.3), ca_pressure: grid(0.1), ca_base: grid(0.2) },
  };
};
const cg = { loaded: 0.38, empty: 0.41 };
const labels = (series: { label: string }[]) => series.map((s) => s.label);

test("the parts of the drag add up to the built-in model", () => {
  const { force, centre } = machCharts({ model: result([0.1, 0.2], [0]), builtIn: null }, result([0.1, 0.2], [0], 0.8), cg, 0, []);
  expect(labels(force)).toEqual(["Friction", "Pressure", "Base", "Coasting", "Burning"]);
  const drawn = alignPane([0.1, 0.2], force);
  expect(drawn[7]![0]).toBeCloseTo(0.6); // top of the stack: line and two edges for each part
  expect(centre[0]!.band!.high[0]).toBe(0.41);
});

test("a database is shown against the built-in model alone, whose parts stay", () => {
  const curves = { model: result([0.1], [0, 4], 2), builtIn: result([0.1], [0, 4]) };
  const { force, slope } = machCharts(curves, null, cg, 0, []);
  expect(labels(force)).toEqual(["Friction", "Pressure", "Base", "Built-in alone", "Coasting"]);
  expect(force[0]!.y[0]).toBe(0.3);
  expect(labels(slope)).toEqual(["Built-in alone", "Flight model"]);
  const { normal } = angleCharts(curves, cg, 0.1, [{ id: "a", name: "sweep", color: "", samples: [sample(0.1, 4), sample(0.3, 4)] }]);
  expect(labels(normal)).toEqual(["Built-in alone", "Flight model", "sweep"]);
  expect(normal[2]!.x).toEqual([4]);
});
