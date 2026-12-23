import { expect, test } from "vitest";
import { analyze, completeVehicle, VEHICLES } from "../../../../mock/vehicles";
import type { MotorSummary } from "../../../api/types";
import { ANY_MOTOR, bayOf, classesOf, matchMotors, restOf, sizesOf, thrustToWeight } from "./choose";

const motor = (manufacturer: string, name: string, cls: string, diameter: number, impulse: number): MotorSummary => ({
  id: `${manufacturer} ${name}`, manufacturer, name, class: cls, diameter, impulse, length: 0.1, average_thrust: 15, burn_time: 3, total_mass: 0.1, propellant_mass: 0.05,
});
const MOTORS = [motor("Estes", "F15", "F", 0.029, 49), motor("AeroTech", "E18", "E", 0.024, 40), motor("Cesaroni", "K360", "K", 0.054, 1280), motor("Loki", "M1882", "M", 0.076, 6300), motor("AeroTech", "M650W", "M", 0.075, 6000)];
const names = (filter: Partial<typeof ANY_MOTOR>) => matchMotors(MOTORS, { ...ANY_MOTOR, ...filter }).map((m) => m.name);

test("motors are found by what is typed, by size, class and impulse", () => {
  expect(names({ text: "aerotech m" })).toEqual(["M650W"]);
  expect(names({ widest: 0.0288 })).toEqual(["F15", "E18"]); // a tube that is a hair too tight on paper
  expect(names({ diameter: 0.075 })).toEqual(["M1882", "M650W"]);
  expect(names({ impulseClass: "M", most: 6100 })).toEqual(["M650W"]);
  expect(names({ least: 45, most: 2000 })).toEqual(["F15", "K360"]);
  expect(sizesOf(MOTORS)).toEqual([0.024, 0.029, 0.054, 0.075]);
  expect(classesOf(MOTORS)).toEqual(["E", "F", "K", "M"]);
});

test("a motor has to fit into its tube, or else the airframe", () => {
  const atlas = VEHICLES.atlas!;
  expect(bayOf(atlas, "stages.0.motors.0", analyze(atlas))).toEqual({ name: "Airframe", diameter: expect.closeTo(0.087) });
  const spec = completeVehicle({
    name: "tubed",
    stages: [{ name: "s", body: [{ type: "body_tube", name: "tube", length: 0.5, diameter: 0.06 }], parts: [{ type: "inner_tube", name: "motor tube", length: 0.12, diameter: 0.031 }, { type: "inner_tube", name: "coupler", length: 0.1, diameter: 0.02, placement: { anchor: "fore" } }], motors: [{ name: "main", motor: "Estes F15" }] }],
  });
  expect(bayOf(spec, "stages.0.motors.0", analyze(spec))).toEqual({ name: "motor tube", diameter: expect.closeTo(0.029) });
});

test("thrust to weight with another motor counts its own mass", () => {
  const atlas = VEHICLES.atlas!;
  const analysis = analyze(atlas);
  const rest = restOf(atlas, "stages.0.motors.0", analysis);
  const [now] = analysis.motors;
  expect(thrustToWeight(rest, { average_thrust: now!.average_thrust, total_mass: now!.mass })).toBeCloseTo(analysis.thrust_to_weight!);
  expect(thrustToWeight(rest, { average_thrust: 30, total_mass: 0.2 })).toBeCloseTo(30 / ((rest.mass + 0.2) * 9.80665));
  const later = { ...atlas, stages: [{ ...atlas.stages[0]!, motors: [{ ...atlas.stages[0]!.motors[0]!, ignition: { event: "apogee" as const, delay: 0, altitude: 0, after: null } }] }] };
  expect(thrustToWeight(restOf(later, "stages.0.motors.0", analysis), { average_thrust: 30, total_mass: 0.2 })).toBeNull();
});
