import type { GrainMotor, MotorMount } from "../src/api/specs";
import type { GrainMotorResult, MotorCurve } from "../src/api/types";

/** A few motors with invented curves, and just enough interior ballistics to design one with round ports. */

function curve(manufacturer: string, name: string, diameter: number, length: number, thrust: number, burn: number, total: number, propellant: number): MotorCurve {
  const shape = [0, 1.8, 1.1, 1.05, 1, 0.95, 0.9, 0.6, 0];
  const time = [0, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9, 0.97, 1].map((t) => t * burn);
  const force = shape.map((f) => f * thrust);
  const spent = time.map((_, i) => time.slice(1, i + 1).reduce((sum, t, k) => sum + 0.5 * (force[k]! + force[k + 1]!) * (t - time[k]!), 0));
  const impulse = spent.at(-1)!;
  return {
    id: `${manufacturer} ${name}`, name, manufacturer, class: classOf(impulse), diameter, length, impulse, average_thrust: impulse / burn, burn_time: burn,
    total_mass: total, propellant_mass: propellant, time, thrust: force, mass: spent.map((s) => total - (propellant * s) / impulse),
  };
}

const classOf = (impulse: number): string => "ABCDEFGHIJKLMNO"[Math.max(0, Math.ceil(Math.log2(impulse / 2.5)))]!;

export const MOTORS = [
  curve("AeroTech", "E18", 0.024, 0.07, 17.5, 2.2, 0.057, 0.021),
  curve("Estes", "F15", 0.029, 0.114, 14.2, 3.45, 0.102, 0.06),
  curve("AeroTech", "G8ST", 0.032, 0.124, 8, 17, 0.129, 0.065),
  curve("Cesaroni", "K360", 0.054, 0.404, 360, 3.5, 1.35, 0.68),
];

/** The motor meant by what a mount holds; undefined for a name that is not in the list. */
export function findMotor(motor: MotorMount["motor"]): MotorCurve | undefined {
  if (typeof motor === "string") return MOTORS.find((m) => m.id === motor);
  return motor.kind === "grain" ? fire(motor) : MOTORS[1];
}

/** Burns every grain as if its port were round. */
export function fire(motor: GrainMotor): GrainMotorResult {
  const throat = (Math.PI / 4) * motor.nozzle.throat_diameter ** 2;
  const areaAt = (depth: number) =>
    motor.grains.reduce((sum, { outer_diameter: outer, core_diameter, length, count }) => {
      const core = core_diameter + 2 * depth;
      const left = length - 2 * depth;
      return core < outer && left > 0 ? sum + count * (Math.PI * core * left + (Math.PI / 2) * (outer ** 2 - core ** 2)) : sum;
    }, 0);
  const [time, depth, kn, pressure]: number[][] = [[0], [0], [areaAt(0) / throat], []] as number[][] as [number[], number[], number[], number[]];
  const pressureOf = (k: number) => 1e6 * (k / 95) ** 1.45;
  while (kn!.at(-1)! > 0 && time!.length < 2000) {
    pressure!.push(pressureOf(kn!.at(-1)!));
    time!.push(time!.at(-1)! + 0.01);
    depth!.push(depth!.at(-1)! + 0.01 * 0.0045 * (pressure!.at(-1)! / 2e6) ** 0.31);
    kn!.push(areaAt(depth!.at(-1)!) / throat);
  }
  pressure!.push(0);
  const thrust = pressure!.map((p) => 1.45 * p * throat);
  const impulse = thrust.reduce((sum, f) => sum + 0.01 * f, 0);
  const propellant = motor.grains.reduce((sum, g) => sum + g.count * 1650 * (Math.PI / 4) * (g.outer_diameter ** 2 - g.core_diameter ** 2) * g.length, 0);
  const burn = time!.at(-1)!;
  const core = Math.min(...motor.grains.map((g) => g.core_diameter));
  return {
    id: motor.name, name: motor.name, manufacturer: "", class: classOf(impulse), diameter: motor.case_diameter, length: motor.case_length, impulse, average_thrust: impulse / burn, burn_time: burn,
    total_mass: motor.case_mass + propellant, propellant_mass: propellant, time: time!, thrust, mass: time!.map((t) => motor.case_mass + propellant * (1 - t / burn)),
    pressure: pressure!, kn: kn!, burned_depth: depth!, specific_impulse: impulse / propellant / 9.80665, port_to_throat: core ? (core / motor.nozzle.throat_diameter) ** 2 : null,
    expansion_ratio: (motor.nozzle.exit_diameter / motor.nozzle.throat_diameter) ** 2, volume_loading: 0.7,
    sections: motor.grains.map((g) => ({
      diameter: g.outer_diameter,
      depth: Array.from({ length: 41 }, (_, i) => Array.from({ length: 41 }, (_, j) => g.outer_diameter * Math.hypot(j / 40 - 0.5, i / 40 - 0.5) - g.core_diameter / 2)),
    })),
  };
}
