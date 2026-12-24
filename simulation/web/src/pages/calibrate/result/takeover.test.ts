import { expect, test } from "vitest";
import type { VehicleSpec } from "../../../api/specs";
import type { ParameterInfo } from "../../../api/types";
import { between, correctionsIn, fixed } from "../../../domain/parameters";
import type { Mission } from "../../fly/setup/mission";
import type { ParameterEstimate, VehicleChange } from "../calibration";
import { corrections, missionWith, remainders, withoutCorrections } from "./takeover";
import { asSeenFrom, isOutdated, missingIn, withChanges } from "./vehicle";

const parameters: ParameterInfo[] = [
  { name: "thrust_scale", size: 1, nominal: 1, unit: "x", group: "motor", doc: "", spread: [0.95, 1.05] },
  { name: "gimbal_gain", size: 2, nominal: 1, unit: "x", group: "gimbal", doc: "", spread: [0.9, 1.1] },
  { name: "ca_scale", size: 1, nominal: 1, unit: "x", group: "aero", doc: "", spread: [0.9, 1.1] },
  { name: "wind_offset", size: 3, nominal: 0, unit: "m/s", group: "air", doc: "", spread: [-3, 3] },
];
const found = (name: string, value: number, deviation: number, component = 0, of_the_day = false) => ({ name, parameter: name.split(".")[0]!, component, value, deviation, of_the_day }) as ParameterEstimate;
const estimates = [found("thrust_scale", 0.95, 0.01), found("gimbal_gain.y", 1.2, 0.05, 1), found("wind_offset.east", 2, 0.5, 0, true)];

test("corrections hold for the rocket, and leave the day out", () => {
  expect(corrections(estimates, parameters)).toEqual({ thrust_scale: fixed(0.95), gimbal_gain: fixed([1, 1.2]) });
});

test("a batch varies by what is left open around what was found, and as usual where nothing was", () => {
  const { thrust_scale: thrust, gimbal_gain: gain } = remainders(estimates, parameters);
  expect(thrust).toEqual({ distribution: "normal", low: 0.93, high: 0.97, nominal: 0.95 });
  expect(gain).toEqual({ distribution: "normal", low: [0.9, 1.1], high: [1.1, 1.3], nominal: [1, 1.2] });
  expect(correctionsIn({ enabled: true, parameters: remainders(estimates, parameters) }).parameters).toEqual(corrections(estimates, parameters)); // its nominal flight
  const standing = { ...estimates[0]!, value: 1, usual: 1 }; // in the vehicle, which the nominal flight has as it is
  expect(remainders([standing], parameters)).toEqual({ thrust_scale: { distribution: "normal", low: 0.98, high: 1.02, nominal: null } });
});

test("the mission goes on from the one that is set", () => {
  const vehicle = { stages: [{ motors: [{ gimbal: null }], parts: [] }] } as unknown as VehicleSpec;
  const mission = { name: "x", flights: 1, controller: { type: "none" }, estimator: { type: "truth" }, dispersions: null } as unknown as Mission;
  const one = missionWith(mission, vehicle, corrections(estimates, parameters), parameters, false);
  expect(one).toMatchObject({ flights: 1, dispersions: { parameters: { thrust_scale: { distribution: "fixed" }, ca_scale: { distribution: "uniform" } } } });
  expect(missionWith(mission, vehicle, {}, parameters, true).flights).toBe(200);
  const own = { ...mission, flights: 500, dispersions: { enabled: true, parameters: { ca_scale: between(0.8, 1.2) } } };
  expect(missionWith(own, vehicle, remainders(estimates, parameters), parameters, true)).toMatchObject({ flights: 500, dispersions: { parameters: { ca_scale: { low: 0.8 }, thrust_scale: { distribution: "normal" } } } });
});

test("what stands in the vehicle does not count in its flights as well", () => {
  const usual = between(0.9, 1.1);
  const mission = { flights: 1, dispersions: { enabled: true, parameters: { ...corrections(estimates, parameters), ca_scale: usual } } } as unknown as Mission;
  const without = withoutCorrections(mission, [corrections([estimates[0]!], parameters), remainders([estimates[0]!], parameters)]);
  expect(Object.keys(without.dispersions!.parameters)).toEqual(["gimbal_gain", "ca_scale"]);
  expect(withoutCorrections(without, [corrections([estimates[0]!], parameters)])).toBe(without);
});

test("a vehicle takes over what was found, once", () => {
  const vehicle = { aero: { drag_factor: 1.1 }, stages: [{ motors: [{ motor: "Estes F15", gimbal: { travel: [1, 1] } }] }] } as unknown as VehicleSpec;
  const changes: VehicleChange[] = [
    { path: "aero.drag_factor", before: 1.1, value: 1.32, parameters: ["ca_scale"] },
    { path: "stages.0.motors.0.motor", before: "Estes F15", value: { kind: "curve", thrust: [0, 9, 0] }, parameters: ["thrust_scale", "burn_time_scale"] },
    { path: "stages.0.motors.0.gimbal.travel", before: [1, 1], value: [1, 1.2], parameters: ["gimbal_gain"] },
  ];
  const drag = found("ca_scale", 1.2, 0.06);
  drag.usual = 1;
  drag.unit = "x";
  const next = withChanges(vehicle, changes.slice(0, 2))!;
  expect(next).toEqual({ aero: { drag_factor: 1.32 }, stages: [{ motors: [{ motor: { kind: "curve", thrust: [0, 9, 0] }, gimbal: { travel: [1, 1] } }] }] });
  expect(missingIn(next, changes)).toEqual([changes[2]]);
  const result = { parameters: [drag, ...estimates], vehicle: changes };
  expect(asSeenFrom(vehicle, result)).toEqual([drag, estimates[0], estimates[1]]);
  expect(asSeenFrom(next, result)).toMatchObject([{ value: 1, deviation: expect.closeTo(0.05, 9) as number }, { value: undefined }, estimates[1]!]);
  expect(corrections(asSeenFrom(next, { ...result, parameters: [drag] }), parameters)).toEqual({});
  expect(withChanges({ ...vehicle, stages: [] }, changes)).toBeNull();
});

test("what the vehicle says something else about by now is not corrected any more", () => {
  const drag = { ...found("ca_scale", 1.2, 0.06), usual: 1, unit: "x" };
  const change: VehicleChange = { path: "aero.drag_factor", before: 1, value: 1.2, parameters: ["ca_scale"] };
  const having = (drag_factor: number) => ({ aero: { drag_factor } }) as VehicleSpec;
  const result = { parameters: [drag], vehicle: [change] };
  // As it was, as this calibration has found it, and as a later one has.
  expect([1, 1.2, 1.212].map((factor) => isOutdated(having(factor), result.vehicle, drag))).toEqual([false, false, true]);
  expect([1, 1.2, 1.212].map((factor) => asSeenFrom(having(factor), result).map((e) => e.value))).toEqual([[1.2], [1], []]);
  expect(asSeenFrom(having(1.212), { ...result, vehicle: [{ ...change, before: undefined }] })).toEqual([drag]); // older results do not say
});
