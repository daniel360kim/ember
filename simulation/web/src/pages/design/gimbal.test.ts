import { expect, test } from "vitest";
import { analyze, VEHICLES } from "../../../mock/vehicles";
import type { MotorMount, VehicleSpec } from "../../api/specs";
import { setIn } from "../../lib/path";
import { clearanceOf, cornerAngle } from "./gimbal";

const atlas = VEHICLES.atlas!;
const path = "stages.0.motors.0";
const clearance = (spec: VehicleSpec) => {
  const analysis = analyze(spec);
  const stations = { ...analysis.stations, main: [0, 0.114] as [number, number] };
  return clearanceOf(spec, path, spec.stages[0]!.motors[0] as MotorMount, { ...analysis, stations });
};

test("a thin motor in a wide tube has room to swing", () => {
  // 29 mm motor of 114 mm, pivot 90 mm above its aft end, in a tube of 87 mm bore, 5 degrees
  const { nozzle, front, gap, touches } = clearance(atlas)!;
  expect(nozzle).toBeCloseTo(0.09 * Math.sin((5 * Math.PI) / 180));
  expect(front).toBeCloseTo(0.024 * Math.sin((5 * Math.PI) / 180));
  expect(gap).toBeCloseTo(0.0435 - 0.09 * Math.sin(cornerAngle(5)) - 0.0145 * Math.cos(cornerAngle(5)));
  expect(touches).toBeNull();
});

test("in a narrow tube the motor touches before the limit", () => {
  const narrow = setIn(atlas, ["stages", 0, "body", 1, "diameter"], 0.041);
  const { gap, touches } = clearance(narrow)!;
  expect(gap).toBeLessThan(0);
  expect(touches).toBeGreaterThan(1);
  expect(touches).toBeLessThan(5);
  expect(clearance(setIn(atlas, ["stages", 0, "motors", 0, "gimbal"], null))).toBeNull();
});

test("a polar mount tilts no further than its limit in any direction", () => {
  const polar = setIn(atlas, ["stages", 0, "motors", 0, "gimbal", "mount"], { type: "polar" });
  const angle = (5 * Math.PI) / 180;
  expect(clearance(polar)!.gap).toBeCloseTo(0.0435 - 0.09 * Math.sin(angle) - 0.0145 * Math.cos(angle));
});
