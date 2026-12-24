import type { ThrustCurve } from "../../../api/specs";
import type { MotorCurve } from "../../../api/types";
import type { ParameterEstimate } from "../calibration";

/** The motor of a vehicle as it turned out to be: its thrust curve with what a flight has said about it. */

/** Parameters that describe the motor alone. */
export const OF_THE_MOTOR = ["thrust_scale", "burn_time_scale", "propellant_mass_scale"];

const G = 9.80665;
/** What the simulator assumes about the grain of a motor that comes from a thrust curve alone; mirrors estimate_envelope in ember_sim/propulsion/data.py. */
const BLACK_POWDER = { isp: 90, density: 1700 };
const COMPOSITE = { density: 1750, port: 0.4 };
const GRAIN = 0.85;

/** The grain of a motor of the library, spelled out, because a curve in a vehicle file has other defaults. */
function grainOf({ propellant_mass: mass, impulse, diameter, length }: MotorCurve): Pick<ThrustCurve, "burn" | "propellant_diameter" | "propellant_length" | "core_diameter"> {
  const end = impulse < BLACK_POWDER.isp * G * mass;
  const outer = GRAIN * diameter;
  const core = end ? 0 : COMPOSITE.port * outer;
  const needed = mass / ((end ? BLACK_POWDER.density : COMPOSITE.density) * (Math.PI / 4) * (outer ** 2 - core ** 2));
  return { burn: end ? "end" : "core", propellant_diameter: outer, propellant_length: Math.min(needed, length), core_diameter: core };
}

const round = (value: number): number => Number(value.toPrecision(6));

/** `estimates`: of the parameters in OF_THE_MOTOR, as far as they were estimated. The burn gets longer at the same impulse, like in the simulator. */
export function motorAsFlown(motor: MotorCurve, estimates: readonly Pick<ParameterEstimate, "parameter" | "value">[]): ThrustCurve {
  const factor = (name: string) => estimates.find((e) => e.parameter === name)?.value ?? 1;
  const [thrust, burn, propellant] = OF_THE_MOTOR.map(factor) as [number, number, number];
  const mass = motor.propellant_mass * propellant;
  return {
    kind: "curve", name: `${motor.name}, as flown`, manufacturer: motor.manufacturer, time: motor.time.map((t) => round(t * burn)), thrust: motor.thrust.map((f) => round((f * thrust) / burn)),
    propellant_mass: round(mass), total_mass: round(motor.total_mass - motor.propellant_mass + mass), diameter: motor.diameter, length: motor.length, propellant_offset: null, exit_diameter: null, case_cg: null, case_inertia: null, ...grainOf(motor),
  };
}
