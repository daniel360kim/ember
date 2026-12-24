import { expect, test } from "vitest";
import { doubtsOf, givensOf } from "./advice";
import type { CalibratedChannel, ParameterEstimate } from "./calibration";

const parameters = ["thrust_scale", "ca_scale", "density_scale"].map((name) => ({ name, usual: 1, interval: [1.02, 1.08], learned: 0.9 })) as ParameterEstimate[];
const channels = (...names: string[]) => names.map((name) => ({ name })) as CalibratedChannel[];
const unity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

test("what acts alike is named together, with what would settle it", () => {
  const [doubt, ...more] = doubtsOf({ parameters, correlations: [[1, 0, 0], [0, 1, -0.99], [0, -0.99, 1]], inseparable: [{ names: ["ca_scale", "density_scale"], text: "" }], channels: channels("altitude") });
  expect(more).toEqual([]);
  expect(doubt!.text).toContain("Drag and air density act alike");
  expect(doubt!.remedies.some((r) => r.includes("temperature and pressure")) && doubt!.remedies.some((r) => r.includes("accelerometer"))).toBe(true);
});

test("nobody is told to fly an instrument that the log already has", () => {
  const ask = (name: string) => doubtsOf({ parameters, correlations: unity, inseparable: [{ names: ["thrust_scale"], text: "" }], channels: channels(name) })[0]!.remedies;
  expect(ask("altitude").join()).toContain("accelerometer");
  expect(ask("specific_force.z").join()).not.toContain("accelerometer");
});

test("what the log hardly tells is a question of its own, too", () => {
  const [thrust, ...others] = parameters;
  const vague = doubtsOf({ parameters: [{ ...thrust!, name: "gimbal_bias.y", usual: 0, interval: [-0.02, 0.01], learned: 0.3 }, ...others], correlations: unity, inseparable: [], channels: channels("altitude") });
  expect(vague.map((d) => d.text)).toEqual(["Gimbal zero, y: this log says little about it."]);
  expect(vague[0]!.remedies.join()).toContain("On the bench");
});

test("a close tie between two estimates is a doubt, too, and says which way", () => {
  const tied = (r: number) => doubtsOf({ parameters, correlations: [[1, r, 0], [r, 1, 0], [0, 0, 1]], inseparable: [], channels: channels("altitude") });
  expect(tied(0.5)).toEqual([]);
  expect(tied(0.95)[0]!.text).toContain("more of both");
  expect(tied(-0.95)[0]!.text).toContain("less of the other");
});

test("what is in doubt without being asked for can often be measured", () => {
  const { names, remedies } = givensOf({ given: [{ name: "dry_mass_scale", unit: "x", usual: 1, spread: 0.03 }, { name: "launch_tilt.x", unit: "rad", usual: 0, spread: 0.0175 }], channels: channels("altitude") });
  expect(names).toEqual(["dry_mass_scale", "launch_tilt.x"]);
  expect(remedies[0]).toContain("Weigh the rocket");
  expect(remedies.join()).toContain("Measure the lean");
});
