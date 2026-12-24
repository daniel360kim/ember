import { useMemo } from "react";
import type { Dispersion, DispersionSpec } from "../api/specs";
import type { Analysis, ParameterInfo } from "../api/types";
import { formatQuantity, humanize } from "../lib/format";
import type { UnitMeta } from "../lib/units";
import { useParameters } from "../state/catalog";
import { useVehicle } from "../state/vehicle";

/** Units people think in; the registry of episode parameters lists only the stored ones. */
const DISPLAY: Record<string, UnitMeta> = {
  m: { unit: "m", display_unit: "mm", display_scale: 1000 },
  rad: { unit: "rad", display_unit: "deg", display_scale: 180 / Math.PI },
  "rad/s": { unit: "rad/s", display_unit: "deg/s", display_scale: 180 / Math.PI },
};

export const parameterUnit = (parameter: Pick<ParameterInfo, "unit">): UnitMeta => DISPLAY[parameter.unit] ?? { unit: parameter.unit };

const GROUPS: Record<string, string> = { motor: "Motor", gimbal: "Gimbal", mass: "Mass", aero: "Aerodynamics", air: "Atmosphere", launch: "Launch", recovery: "Recovery", sensor: "Sensors" };

export const parameterGroup = (group: string): string => GROUPS[group] ?? humanize(group);

/** Whether a parameter says something about one launch, not about the rocket; mirrors _OF_THE_DAY in ember_sim/sysid/calibrate.py. */
export const isOfTheDay = ({ group }: Pick<ParameterInfo, "group">): boolean => group === "air" || group === "launch";

/** What a parameter is about. The names in the registry also say how it is applied: "scale" multiplies, "offset" adds. */
const LABELS: Record<string, string> = {
  thrust_scale: "Total impulse", burn_time_scale: "Burn time", propellant_mass_scale: "Propellant mass", thrust_misalign: "Thrust misalignment", gimbal_bias: "Gimbal zero", gimbal_gain: "Gimbal travel", gimbal_tau_scale: "Servo lag", gimbal_rate_scale: "Servo speed",
  gimbal_backlash: "Gimbal free play", dry_mass_scale: "Airframe mass", inertia_scale: "Inertia", ca_scale: "Drag", cn_scale: "Normal force", damping_scale: "Aerodynamic damping", roll_moment_bias: "Roll moment",
  density_scale: "Air density", temperature_offset: "Air temperature", wind_scale: "Wind strength", wind_offset: "Extra wind", turbulence_scale: "Turbulence", gust_seed: "Pattern of gusts", chute_cd_scale: "Canopy drag",
  deploy_delay: "Opening delay", gyro_scale_error: "Gyro scale", accel_bias: "Accelerometer bias", imu_misalign: "IMU misalignment", baro_bias: "Barometer bias", sensor_noise_scale: "Sensor noise",
};

/** Name of an episode parameter for people. */
export const parameterLabel = (name: string): string => LABELS[name] ?? humanize(name);

const AXES: Record<string, readonly string[]> = { wind_offset: ["east", "north", "up"] };
const BODY_AXES = ["x", "y", "z"];

type Value = Dispersion["low"];

/** A parameter that varies evenly between two limits, around what the vehicle or the weather say. */
export const between = (low: Value, high: Value): Dispersion => ({ distribution: "uniform", low, high, nominal: null });

/** A parameter that has the same value in every flight. */
export const fixed = (value: Value): Dispersion => ({ distribution: "fixed", low: value, high: null, nominal: null });

/**
 * What sets the nominal flight apart from what the vehicle and the weather say: values that hold for every flight, and those around which others vary;
 * mirrors DispersionSpec.corrections. Without a word about dispersions, everything varies as usual around that.
 */
export function correctionsIn(dispersions: DispersionSpec | null): DispersionSpec {
  const values = Object.entries(dispersions?.enabled ? dispersions.parameters : {}).map(([name, d]) => [name, d.distribution === "fixed" ? d.low : d.nominal] as const);
  return { enabled: true, parameters: Object.fromEntries(values.flatMap(([name, value]) => (value == null ? [] : [[name, fixed(value)]]))) }; // older settings know no nominal values
}

/** Names of the parameters that differ between flights. Those that are fixed do not. */
export const variedIn = ({ enabled, parameters }: DispersionSpec): string[] => Object.keys(enabled ? parameters : {}).filter((name) => parameters[name]!.distribution !== "fixed");

/** What a value of a parameter changes: "Total impulse -3.5 %", "Gimbal zero x +0.32°, y -0.11°". */
export function correctionText(parameter: ParameterInfo, value: Value): string {
  const { name, size, unit, nominal } = parameter;
  const factor = unit === "x";
  const meta = factor ? { display_unit: "%", display_scale: 100 / nominal } : parameterUnit(parameter);
  const values = Array.isArray(value) ? value : Array.from({ length: size }, () => value);
  const changes = values.map((v, i) => ({ axis: size > 1 ? `${(AXES[name] ?? BODY_AXES)[i]} ` : "", change: v - nominal })).filter(({ change }) => Math.abs(change) > 1e-9);
  const text = changes.map(({ axis, change }) => `${axis}${change > 0 ? "+" : ""}${formatQuantity(change, meta, 2)}`).join(", ");
  return `${parameterLabel(name)} ${text || "as usual"}`;
}

/** Parameters by group, in the order of the registry. */
export function parametersByGroup(parameters: readonly ParameterInfo[]): [string, ParameterInfo[]][] {
  const groups = new Map<string, ParameterInfo[]>();
  for (const p of parameters) groups.set(p.group, [...(groups.get(p.group) ?? []), p]);
  return [...groups];
}

// --- usual spreads -------------------------------------------------------------------------

/** The parameters with the spreads that are usual for a rocket. */
export const parametersFor = (known: readonly ParameterInfo[], { spreads }: Pick<Analysis, "spreads">): ParameterInfo[] => known.map((p) => ({ ...p, spread: spreads[p.name] ?? p.spread }));

/** The same for the open vehicle, or for any rocket as long as nothing is known about this one. Null until the list is there. */
export function useVehicleParameters(): ParameterInfo[] | null {
  const { data } = useParameters();
  const analysis = useVehicle((s) => s.analysis);
  return useMemo(() => data && (analysis ? parametersFor(data, analysis) : data), [data, analysis]);
}

/** Uniform over the usual spread, as round numbers in the unit people see. The air as a whole moves sideways but does not rise or sink. */
export function typicalDispersion(parameter: ParameterInfo): Dispersion {
  const { name, spread } = parameter;
  const { display_scale: scale = 1 } = parameterUnit(parameter);
  const [low, high] = spread.map((limit) => (scale === 1 ? limit : Number((limit * scale).toPrecision(2)) / scale)) as [number, number];
  return name === "wind_offset" ? between([low, low, 0], [high, high, 0]) : between(low, high);
}

/** Every parameter varied over its usual spread. */
export const typicalDispersions = (parameters: readonly ParameterInfo[]): Record<string, Dispersion> => Object.fromEntries(parameters.map((p) => [p.name, typicalDispersion(p)]));

/** What it means when a mission, a comparison, a search or a training says nothing about dispersions. `groups`: those that make a difference to it. */
export const usualDispersions = (parameters: readonly ParameterInfo[], groups: readonly string[]): DispersionSpec => ({
  enabled: true, parameters: typicalDispersions(parameters.filter((p) => groups.includes(p.group))),
});
