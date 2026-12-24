import { expect, test } from "vitest";
import type { VehicleSpec } from "../../../api/specs";
import type { ParameterInfo, RunInfo } from "../../../api/types";
import type { ParameterEstimate } from "../../calibrate/calibration";
import { calibrationsOf, correctionsFor, differences } from "./rocket";

const parameters = [
  { name: "thrust_scale", group: "motor", size: 1, nominal: 1 }, { name: "ca_scale", group: "aero", size: 1, nominal: 1 }, { name: "wind_offset", group: "air", size: 3, nominal: 0 }, { name: "launch_tilt", group: "launch", size: 2, nominal: 0 },
] as ParameterInfo[];
const fixed = (low: number) => ({ distribution: "fixed" as const, low, high: null });
const run = (id: string, vehicle: string | undefined, dispersions: object | undefined, kind = "calibrate") => ({ id, name: id, kind, vehicle, summary: { dispersions } }) as unknown as RunInfo;

test("calibrations of this rocket, without what is about one day", () => {
  const runs = [
    run("a", "Atlas", { thrust_scale: fixed(0.95), wind_offset: fixed(2) }), run("only the wind", "Atlas", { wind_offset: fixed(2) }), run("other rocket", "Sparrow", { thrust_scale: fixed(1.1) }),
    run("no result", "Atlas", undefined), run("flight", "Atlas", { thrust_scale: fixed(1.1) }, "flight"), run("old", undefined, { thrust_scale: fixed(1.1) }),
  ];
  expect(calibrationsOf("Atlas", runs, parameters).map((r) => r.id)).toEqual(["a"]);
});

test("what the vehicle has taken over is not corrected as well", () => {
  const estimate = (parameter: string, value: number, usual: number, of_the_day = false) => ({ name: parameter, parameter, component: 0, value, usual, unit: usual === 1 ? "x" : "m/s", deviation: 0.01, of_the_day }) as ParameterEstimate;
  const result = {
    parameters: [estimate("thrust_scale", 0.95, 1), estimate("ca_scale", 1.2, 1), estimate("wind_offset", 2, 0, true)],
    vehicle: [{ path: "aero.drag_factor", value: 1.2, parameters: ["ca_scale"] }],
  };
  const before = { aero: { drag_factor: 1 } } as VehicleSpec;
  expect(correctionsFor(before, result, parameters)).toEqual({ thrust_scale: fixed(0.95), ca_scale: fixed(1.2) });
  expect(correctionsFor({ ...before, aero: { ...before.aero, drag_factor: 1.2 } }, result, parameters)).toEqual({ thrust_scale: fixed(0.95) });
  expect(correctionsFor(before, { parameters: result.parameters }, parameters)).toHaveProperty("ca_scale");
});

test("what makes the rocket of a calibration different is said, and what is left out", () => {
  const drag = { path: "aero.drag_factor", before: 1, value: 1.2, parameters: ["ca_scale"] };
  const having = (drag_factor: number) => ({ aero: { drag_factor } }) as VehicleSpec;
  const estimate = { name: "ca_scale", parameter: "ca_scale", component: 0, value: 1.2, usual: 1, unit: "x", deviation: 0.01, of_the_day: false } as ParameterEstimate;
  const known = [{ ...parameters[1]!, unit: "x" }];
  const told = (factor: number) => differences(having(factor), { parameters: [estimate], vehicle: [drag] }, known).replaceAll("\u00a0", " ");
  expect(told(1)).toBe("Drag +20 %, as this calibration has found.");
  expect(told(1.2)).toBe("The file has all that this calibration has found.");
  expect(told(1.3)).toBe("Without drag: the file says something else there by now than it did for this calibration.");
});
