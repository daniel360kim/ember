import { expect, test } from "vitest";
import type { VehicleSpec } from "../../../api/specs";
import type { MotorCurve, ParameterInfo } from "../../../api/types";
import type { Mission } from "../../fly/setup/mission";
import type { ParameterEstimate } from "../calibration";
import { motorAsFlown } from "./motor";
import { corrections, missionWith, remainders } from "./takeover";

const parameters: ParameterInfo[] = [
  { name: "thrust_scale", size: 1, nominal: 1, unit: "x", group: "motor", doc: "", spread: [0.95, 1.05] },
  { name: "gimbal_gain", size: 2, nominal: 1, unit: "x", group: "gimbal", doc: "", spread: [0.9, 1.1] },
  { name: "ca_scale", size: 1, nominal: 1, unit: "x", group: "aero", doc: "", spread: [0.9, 1.1] },
  { name: "wind_offset", size: 3, nominal: 0, unit: "m/s", group: "air", doc: "", spread: [-3, 3] },
];
const found = (name: string, value: number, deviation: number, component = 0, of_the_day = false) => ({ name, parameter: name.split(".")[0]!, component, value, deviation, of_the_day }) as ParameterEstimate;
const estimates = [found("thrust_scale", 0.95, 0.01), found("gimbal_gain.y", 1.2, 0.05, 1), found("wind_offset.east", 2, 0.5, 0, true)];

test("corrections hold for the rocket, and leave the day out", () => {
  expect(corrections(estimates, parameters)).toEqual({ thrust_scale: { distribution: "fixed", low: 0.95, high: null }, gimbal_gain: { distribution: "fixed", low: [1, 1.2], high: null } });
});

test("a batch varies by what is left open, and as usual where nothing was found", () => {
  const { thrust_scale: thrust, gimbal_gain: gain } = remainders(estimates, parameters);
  expect(thrust).toEqual({ distribution: "normal", low: 0.93, high: 0.97 });
  expect(gain).toEqual({ distribution: "normal", low: [0.9, 1.1], high: [1.1, 1.3] });
});

test("the mission goes on from the one that is set", () => {
  const vehicle = { stages: [{ motors: [{ gimbal: null }], parts: [] }] } as unknown as VehicleSpec;
  const mission = { name: "x", flights: 1, controller: { type: "none" }, estimator: { type: "truth" }, dispersions: { enabled: true, parameters: {} } } as unknown as Mission;
  const one = missionWith(mission, vehicle, corrections(estimates, parameters), parameters, false);
  expect([one.flights, one.dispersions.parameters.thrust_scale!.distribution, one.dispersions.parameters.ca_scale!.distribution]).toEqual([1, "fixed", "uniform"]);
  expect(missionWith(mission, vehicle, {}, parameters, true).flights).toBe(200);
  const own = { ...mission, flights: 500, dispersions: { enabled: true, parameters: { ca_scale: { distribution: "uniform" as const, low: 0.8, high: 1.2 } } } };
  expect(missionWith(own, vehicle, remainders(estimates, parameters), parameters, true)).toMatchObject({ flights: 500, dispersions: { parameters: { ca_scale: { low: 0.8 }, thrust_scale: { distribution: "normal" } } } });
});

test("the motor as flown has the thrust, the burn and the impulse that were found", () => {
  const motor = { name: "Estes F15", manufacturer: "Estes", diameter: 0.029, length: 0.114, impulse: 49.6, propellant_mass: 0.06, total_mass: 0.102, time: [0, 1, 3.4], thrust: [0, 20, 0] } as MotorCurve;
  const flown = motorAsFlown(motor, [found("thrust_scale", 0.95, 0), found("burn_time_scale", 1.03, 0)]);
  const impulse = (time: number[], thrust: number[]) => time.slice(1).reduce((sum, t, i) => sum + ((t - time[i]!) * (thrust[i]! + thrust[i + 1]!)) / 2, 0);
  expect(flown.time.at(-1)).toBeCloseTo(3.4 * 1.03, 5);
  expect(impulse(flown.time, flown.thrust) / impulse(motor.time, motor.thrust)).toBeCloseTo(0.95, 5);
  expect([flown.burn, flown.core_diameter, flown.propellant_mass, flown.total_mass]).toEqual(["end", 0, 0.06, 0.102]);
  expect(motorAsFlown({ ...motor, impulse: 120 }, [found("propellant_mass_scale", 1.02, 0)])).toMatchObject({ burn: "core", propellant_mass: 0.0612, total_mass: 0.1032 });
});
