import { expect, test } from "vitest";
import type { VehicleSpec } from "../../api/specs";
import type { LogReading, LogSignal } from "../../api/types";
import { kindOf, obstacleTo, offered, proposed, situationOf, spreadText, unknownLabel, usable, withLabels } from "./unknowns";

const signal = (end: number): LogSignal => ({ label: "", unit: "", display_unit: "", display_scale: 1, group: "", source: "", rate: 50, noise: 0, time: [0, end], value: [0, 0] });
const log = (names: string[], apogee: number | null = 10, end = 60): Pick<LogReading, "signals" | "apogee"> => ({ signals: Object.fromEntries(names.map((n) => [n, signal(end)])), apogee });
const rocket = (gimbal: boolean, parts: object[] = [{ type: "parachute" }]) => ({ stages: [{ motors: [{ gimbal: gimbal ? {} : null }], parts }] }) as unknown as VehicleSpec;
const COMPUTER = ["altitude", "specific_force.z", "omega.x", "omega.y", "quaternion.x", "quaternion.y", "quaternion.z", "quaternion.w", "gimbal_command.x", "gimbal_command.y"];

test("the proposal follows from the rocket and from what the log holds", () => {
  const plain = rocket(false);
  expect(proposed(situationOf(log(["altitude"]), plain))).toEqual(["thrust_scale", "ca_scale"]);
  expect(proposed(situationOf(log(["altitude", "specific_force.z"]), plain))).toEqual(["thrust_scale", "burn_time_scale", "ca_scale"]);
  expect(proposed(situationOf(log(["altitude", "position.east", "position.north"]), plain))).toContain("wind_offset.east");
  // A steered rocket is slow and compared while it burns only, so its drag hardly shows. The nozzle does.
  expect(proposed(situationOf(log(COMPUTER), rocket(true)))).toEqual(["thrust_scale", "burn_time_scale", "gimbal_bias", "gimbal_gain"]);
  expect(proposed(situationOf(log(["altitude"]), rocket(true)))).toEqual(["thrust_scale"]);
});

test("what cannot be asked for is not offered, or says why", () => {
  const ids = (names: string[], vehicle: VehicleSpec) => offered(situationOf(log(names), vehicle)).map((g) => g.id);
  expect(ids(["altitude"], rocket(false))).not.toContain("gimbal");
  expect(ids(COMPUTER, rocket(true))).not.toContain("recovery");
  expect(ids(["altitude"], rocket(false, []))).not.toContain("recovery");
  expect(obstacleTo("gimbal", situationOf(log(["altitude"]), rocket(true)))).toContain("nozzle commands");
  expect(obstacleTo("gimbal", situationOf(log(COMPUTER), rocket(true)))).toBeNull();
  expect(obstacleTo("recovery", situationOf(log(["altitude"], 10, 11), rocket(false)))).toContain("ends before");
  // What was chosen for another rocket is dropped, and the order is that of the form.
  expect(usable(["ca_scale", "gimbal_gain", "thrust_scale"], situationOf(log(COMPUTER), rocket(false)))).toEqual(["thrust_scale", "ca_scale"]);
});

test("usual spreads in the units of the workshop", () => {
  expect(spreadText({ unit: "x", nominal: 1, spread: [0.95, 1.05] })).toBe("±5 %");
  expect(spreadText({ unit: "x", nominal: 1, spread: [0.7, 1.4] })).toBe("-30 to +40 %");
  expect(spreadText({ unit: "rad", nominal: 0, spread: [-0.0087, 0.0087] })).toBe("±0.5°");
  expect(spreadText({ unit: "m", nominal: 0, spread: [-0.003, 0.003] })).toBe("±3 mm");
  expect(spreadText({ unit: "s", nominal: 0, spread: [0, 0.5] })).toBe("up to 0.5 s");
});

test("names of parameters, also inside texts of the server", () => {
  expect(unknownLabel("gimbal_bias.x")).toBe("Gimbal zero, x");
  expect(unknownLabel("barometer lag")).toBe("barometer lag");
  expect(withLabels("ca_scale = 1.4 is 3.2 times its usual spread away; see gimbal_gain.y and time_offset")).toBe("drag = 1.4 is 3.2 times its usual spread away; see gimbal travel, y and time_offset");
  expect(kindOf("wind_offset.east", [{ name: "wind_offset", size: 3, nominal: 0, unit: "m/s", group: "air", doc: "", spread: [-3, 3] }])).toEqual({ unit: "m/s", usual: 0 });
});
