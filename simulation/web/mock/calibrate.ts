import type { CalibrationSpec, ThrustCurve, VehicleSpec } from "../src/api/specs";
import type { HowToRead, LogFile, LogReading, LogSignal, MetricsRow, MotorCurve, ParameterInfo } from "../src/api/types";
import { getIn } from "../src/lib/path";
import type { Calibration, CalibratedChannel, ParameterEstimate, VehicleChange } from "../src/pages/calibrate/calibration";
import parameters from "./fixtures/parameters.json";
import { findMotor } from "./motors";
import { random } from "./random";

/** Flight logs, and what a calibration finds in them. Every flight goes up for two seconds of thrust, and coasts without air. */

const G = 9.80665;
const PAD = 2;
const BURN = 2;
const known = parameters as unknown as ParameterInfo[];

/** Thrust that is `scale` times the usual one, at a time after liftoff: height and what an accelerometer feels. */
function climb(t: number, scale: number): { height: number; force: number } {
  const push = 45 * scale;
  const [boost, coast] = [Math.min(Math.max(t, 0), BURN), Math.max(0, t - BURN)];
  const top = BURN + ((push - G) * BURN) / G;
  if (t > top) return { height: Math.max(0, climb(top, scale).height - 5 * (t - top)), force: G };
  return { height: ((push - G) * boost ** 2) / 2 + (push - G) * BURN * coast - (G * coast ** 2) / 2, force: t <= 0 ? G : t < BURN ? push : 0 };
}

const TITLES: Record<string, string> = { time: "Time (s)", altitude: "Altitude (ft)", "specific_force.z": "Accel (G)" };
const SCALES: Record<string, number> = { altitude: 0.3048, "specific_force.z": G };
const quantities: LogReading["quantities"] = {
  time: { label: "Time", unit: "s", group: "Clock" }, altitude: { label: "Altitude by barometer", unit: "m", group: "Barometer" },
  "specific_force.z": { label: "Specific force along the rocket", unit: "m/s^2", group: "Accelerometer" }, "position.up": { label: "Height by satellite", unit: "m", group: "Receiver" },
};

const files = new Map<string, LogFile>();

export function keepLog(name: string, simulated: LogFile["simulated"] = null): LogFile {
  const file: LogFile = { id: name, path: `configs/logs/${name}`, modified: new Date().toISOString(), size: 48_000, simulated };
  files.set(name, file);
  return file;
}

keepLog("altimeter 12.csv");

export const listLogs = (): LogFile[] => [...files.values()];
export const findLog = (id: string): LogFile | undefined => files.get(id);
export const dropLog = (id: string): boolean => files.delete(id);

export const exampleOf = (vehicle: string | VehicleSpec): LogFile => {
  const name = typeof vehicle === "string" ? vehicle : vehicle.name;
  return keepLog(`${name} simulated.csv`, { vehicle: name, parameters: DIFFERENT });
};

/** Every log is a table of the same altimeter. A quantity whose column is not named is not there. */
export function readLog({ id, path, simulated }: LogFile, how?: Partial<HowToRead>): LogReading {
  const guesses = TITLES;
  const chosen = how?.columns && Object.keys(how.columns).length > 0 ? how.columns : guesses;
  const time = Array.from({ length: 600 }, (_, i) => i * 0.05);
  const noise = random(3);
  const signal = (quantity: string, value: (t: number) => number, size: number): [string, LogSignal][] =>
    chosen[quantity] ? [[quantity, { ...quantities[quantity]!, display_unit: "", display_scale: 1, source: chosen[quantity], rate: 20, noise: size, time, value: time.map((t) => value(t - PAD) + size * noise.normal()) }]] : [];
  const problem = chosen.time ? null : { key: "columns", text: `which column of ${id} is the time? Name it in 'columns'` };
  return {
    id, path, simulated, guesses, scales: SCALES, quantities, problem, columns: [...Object.values(TITLES), "Battery (V)"], notes: [],
    preview: [0, 1, 2].map((i) => [(0.05 * i).toFixed(2), "0.3", "1.00", "7.41"]),
    signals: problem ? {} : Object.fromEntries([...signal("altitude", (t) => climb(t, 0.95).height, 0.4), ...signal("specific_force.z", (t) => climb(t, 0.95).force, 0.3)]),
    liftoff: problem ? null : { time: how?.time_offset ?? PAD, uncertainty: how?.time_offset == null ? 0.03 : 0, method: how?.time_offset == null ? "first push of the accelerometer" : "as given" }, apogee: problem ? null : 11,
  };
}

/** What is different about the rocket of every log. */
const DIFFERENT: Record<string, number> = { thrust_scale: 0.95, ca_scale: 1.12 };

/** What was asked for, found with an error of its uncertainty. */
function estimatesOf(names: readonly string[]): ParameterEstimate[] {
  const draw = random(11);
  return names.map((name): ParameterEstimate => {
    const [parameter = name, axis] = name.split(".");
    const { unit, nominal, spread, group } = known.find((p) => p.name === parameter)!;
    const width = ((spread?.[1] ?? 0.1) - nominal) || 0.1;
    const deviation = 0.25 * width;
    const value = (DIFFERENT[parameter] ?? nominal) + 0.7 * deviation * draw.normal();
    return { name, parameter, component: Math.max(0, ["x", "y", "z"].indexOf(axis ?? "x"), ["east", "north", "up"].indexOf(axis ?? "east")), unit, usual: nominal, spread: width, value, deviation, interval: [value - 1.96 * deviation, value + 1.96 * deviation], learned: 0.94, of_the_day: group === "air" || group === "launch" };
  });
}

/** One entry for each component of a parameter with several, as the server has them. */
const componentsOf = (names: readonly string[]): string[] =>
  names.flatMap((name) => {
    const size = known.find((p) => p.name === name)?.size ?? 1;
    return size === 1 ? [name] : ["x", "y", "z"].slice(0, size).map((axis) => `${name}.${axis}`);
  });

/** What has to stand in the vehicle file: thrust, drag, and the linkage of the nozzle. */
function changesOf(vehicle: VehicleSpec, estimates: readonly ParameterEstimate[]): VehicleChange[] {
  const { aero, stages } = vehicle;
  const found = (parameter: string, i = 0) => estimates.find((e) => e.parameter === parameter && e.component === i)?.value;
  const change = (parameters: string[], path: string, value: unknown): VehicleChange[] => {
    const known = parameters.filter((name) => estimates.some((e) => e.parameter === name));
    return known.length === 0 ? [] : [{ path, before: getIn(vehicle, path.split(".")), value, parameters: known }];
  };
  const mounts = stages.flatMap(({ motors }, s) => motors.map((mount, m) => ({ ...mount, path: `stages.${s}.motors.${m}` })));
  return [
    ...change(["ca_scale"], "aero.drag_factor", aero.drag_factor * (found("ca_scale") ?? 1)),
    ...mounts.flatMap(({ motor, gimbal, path }) => [
      ...change(["thrust_scale", "burn_time_scale"], `${path}.motor`, asFlown(findMotor(motor)!, found("thrust_scale") ?? 1, found("burn_time_scale") ?? 1)),
      ...(gimbal ? change(["gimbal_bias"], `${path}.gimbal.zero_deg`, gimbal.zero_deg.map((old, i) => old + ((found("gimbal_bias", i) ?? 0) * 180) / Math.PI)) : []),
      ...(gimbal ? change(["gimbal_gain"], `${path}.gimbal.travel`, gimbal.travel.map((old, i) => old * (found("gimbal_gain", i) ?? 1))) : []),
    ]),
  ];
}

const asFlown = ({ name, manufacturer, time, thrust, propellant_mass, total_mass, diameter, length }: MotorCurve, scale: number, burn: number): ThrustCurve => ({
  kind: "curve", name: `${name}, as flown`, manufacturer, time: time.map((t) => t * burn), thrust: thrust.map((f) => (f * scale) / burn), propellant_mass, total_mass, diameter, length,
  propellant_diameter: null, propellant_length: null, propellant_offset: null, core_diameter: 0, burn: "end", exit_diameter: null, case_cg: null, case_inertia: null,
});

export function calibrationOf(config: Pick<CalibrationSpec, "parameters" | "log" | "vehicle">): Calibration {
  const estimates = estimatesOf(componentsOf(config.parameters));
  const time = Array.from({ length: 90 }, (_, i) => 0.1 * (i + 1));
  const channel = (name: string, unit: string, read: (scale: number) => number[], width: number): CalibratedChannel => {
    const [recorded, before, after] = [0.95, 1, 0.952].map(read) as [number[], number[], number[]];
    const off = (other: number[]) => Math.sqrt(recorded.reduce((sum, r, i) => sum + (r - other[i]!) ** 2, 0) / recorded.length);
    return { name, label: name, unit, display_unit: unit === "m" ? "" : "g", display_scale: unit === "m" ? 1 : 1 / G, time, recorded, before, after, low: after.map((v) => v - width), high: after.map((v) => v + width), weight: time.map(() => 1), misfit: { fitted: { before: off(before), after: off(after) } } };
  };
  const heights = (scale: number) => time.map((t) => climb(t, scale).height);
  const [recorded, before, after] = [0.95, 1, 0.952].map((scale) => Math.max(...heights(scale))) as [number, number, number];
  return {
    parameters: estimates,
    instruments: [
      { name: "barometer lag", unit: "s", usual: 0.1, spread: 0.25, value: 0.14, deviation: 0.03, interval: [0.08, 0.2], learned: 0.98 },
      { name: "barometer scale", unit: "x", usual: 1, spread: 0.04, value: 0.98, deviation: 0.02, interval: [0.94, 1.02], learned: 0.75 },
    ],
    given: [{ name: "dry_mass_scale", unit: "x", usual: 1, spread: 0.03 }], vehicle: typeof config.vehicle === "string" ? [] : changesOf(config.vehicle, estimates), correlations: estimates.map((_, i) => estimates.map((__, k) => (i === k ? 1 : 0.4))), inseparable: [],
    channels: [channel("altitude", "m", heights, 3), channel("specific_force.z", "m/s^2", (scale) => time.map((t) => climb(t, scale).force), 0.6)],
    errors: { force: { strength: 0.03, time: 1 } }, apogee: { recorded, before, after, flown: after / 0.98 },
    log: { name: config.log.split("/").at(-1)!, liftoff: { time: PAD, uncertainty: 0.03, method: "first push of the accelerometer" }, states: [] },
    window: [0, 9], horizon: 9, iterations: 5, converged: true, bend: 0.4, notes: [],
  };
}

export const calibrationSummary = ({ parameters: found, apogee }: Calibration) => ({ parameters: Object.fromEntries(found.map(({ name, value, deviation }) => [name, { value, deviation }])), apogee, converged: true });

/** What the fit has got to after a round. */
export const calibrationRow = ({ parameters: found }: Calibration, i: number): MetricsRow => ({ iteration: i, cost: 40 * Math.exp(-i) + 3, ...Object.fromEntries(found.map(({ name, usual, value }) => [name, usual + (value - usual) * (1 - Math.exp(-1.5 * (i + 1)))])) });
