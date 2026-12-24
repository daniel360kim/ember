import { expect, test } from "vitest";
import type { EnvironmentSpec, VehicleSpec } from "../../api/specs";
import { doubtsOf, givensOf, knownOf, type Known } from "./advice";
import type { CalibratedChannel, ParameterEstimate } from "./calibration";

const parameters = ["thrust_scale", "ca_scale", "density_scale"].map((name) => ({ name, usual: 1, interval: [1.02, 1.08], learned: 0.9 })) as ParameterEstimate[];
const nothing: Known = { forces: false, position: false, weight: false, inertia: false, weather: false, air: false };
const unity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

test("what acts alike is named together, with what would settle it", () => {
  const [doubt, ...more] = doubtsOf({ parameters, correlations: [[1, 0, 0], [0, 1, -0.99], [0, -0.99, 1]], inseparable: [{ names: ["ca_scale", "density_scale"], text: "" }] }, nothing);
  expect(more).toEqual([]);
  expect(doubt!.text).toContain("Drag and air density act alike");
  expect(doubt!.remedies.some((r) => r.includes("temperature and pressure")) && doubt!.remedies.some((r) => r.includes("accelerometer"))).toBe(true);
});

test("nobody is told to do what has been done", () => {
  const vehicle = (measured: object | null) => ({ stages: [{ measured }] }) as unknown as VehicleSpec;
  const environment = (model: string) => ({ atmosphere: { model, source: "" }, wind: { model } }) as unknown as EnvironmentSpec;
  const known = (names: string[], measured: object | null, air: string) => knownOf({ channels: names.map((name) => ({ name })) as CalibratedChannel[] }, { vehicle: vehicle(measured), environment: environment(air) });
  expect(known(["altitude"], null, "standard")).toEqual(nothing);
  const all = known(["altitude", "specific_force.z", "position.east"], { mass: 9, inertia: [1, 1, 0.1] }, "profile");
  expect(all).toEqual({ forces: true, position: true, weight: true, inertia: true, weather: true, air: true });
  expect(known([], { mass: 9, inertia: null }, "offset")).toEqual({ ...nothing, weight: true, air: true });

  const doubts = (have: Known) => doubtsOf({ parameters, correlations: unity, inseparable: [{ names: ["thrust_scale"], text: "" }] }, have)[0]!.remedies.join();
  expect(doubts(nothing)).toContain("accelerometer");
  expect(doubts(all)).toBe("");
  const given = ["dry_mass_scale", "wind_offset.east", "launch_tilt.x"].map((name) => ({ name, unit: "", usual: 0, spread: 1 }));
  expect(givensOf({ given }, all).remedies.map((r) => r.split(" ")[0])).toEqual(["Measure"]);
});

test("what the log hardly tells is a question of its own, too", () => {
  const [thrust, ...others] = parameters;
  const vague = doubtsOf({ parameters: [{ ...thrust!, name: "gimbal_bias.y", usual: 0, interval: [-0.02, 0.01], learned: 0.3 }, ...others], correlations: unity, inseparable: [] }, nothing);
  expect(vague.map((d) => d.text)).toEqual(["Gimbal zero, y: this log says little about it."]);
  expect(vague[0]!.remedies.join()).toContain("On the bench");
});

test("a close tie between two estimates is a doubt, too, and says which way", () => {
  const tied = (r: number) => doubtsOf({ parameters, correlations: [[1, r, 0], [r, 1, 0], [0, 0, 1]], inseparable: [] }, nothing);
  expect(tied(0.5)).toEqual([]);
  expect(tied(0.95)[0]!.text).toContain("more of both");
  expect(tied(-0.95)[0]!.text).toContain("less of the other");
});

test("what is in doubt without being asked for can often be measured", () => {
  const { names, remedies } = givensOf({ given: [{ name: "dry_mass_scale", unit: "x", usual: 1, spread: 0.03 }, { name: "launch_tilt.x", unit: "rad", usual: 0, spread: 0.0175 }] }, nothing);
  expect(names).toEqual(["dry_mass_scale", "launch_tilt.x"]);
  expect(remedies[0]).toContain("Weigh the rocket");
  expect(remedies.join()).toContain("Measure the lean");
});
