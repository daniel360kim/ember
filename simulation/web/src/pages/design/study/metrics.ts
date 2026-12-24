import type { DesignConstraint, OptimizationSpec } from "../../../api/specs";
import type { Analysis } from "../../../api/types";
import { MAX_TILT } from "../../../domain/figures";
import { formatQuantity } from "../../../lib/format";
import type { UnitMeta } from "../../../lib/units";

/** The numbers by which designs are judged. */

export type Metric = DesignConstraint["metric"] | "drift";
export type Objective = OptimizationSpec["objective"];
export type Side = "low" | "high";

interface MetricInfo {
  label: string;
  meta: UnitMeta;
  /** A change that is worth talking about, SI. */
  step: number;
  /** What it means, where the name does not say it. */
  hint?: string;
}

const G = 9.80665;
const RAD = Math.PI / 180;

/** In the order in which results show them. */
export const METRICS: Record<Metric, MetricInfo> = {
  apogee: { label: "Apogee", meta: { unit: "m" }, step: 1, hint: "Above the pad, in the nominal flight" },
  drift: { label: "Drift", meta: { unit: "m" }, step: 10, hint: "From the pad to where it lands" },
  wind_limit: { label: "Wind it withstands", meta: { unit: "m/s" }, step: 1, hint: "The strongest steady wind, 2 m above the ground, in which it stays within 30° of the vertical until burnout. With gusts and everything else that varies it is less" },
  max_tilt: { label: "Max tilt", meta: { unit: "rad", display_unit: "deg", display_scale: 1 / RAD }, step: RAD, hint: `${MAX_TILT}, in the wind of this study` },
  nozzle_use: { label: "Nozzle travel used", meta: { display_unit: "%", display_scale: 100 }, step: 0.1, hint: "What the nozzle needs of its travel at most, in the wind of this study. The rest is there for gusts" },
  min_stability: { label: "Least stability", meta: { unit: "cal" }, step: 0.1, hint: "How far the CG lies ahead of the CP at least, in diameters, from leaving the rail or rod to burnout" },
  max_stability: { label: "Largest stability", meta: { unit: "cal" }, step: 0.1, hint: "How far the CG lies ahead of the CP at most, in diameters, from leaving the rail or rod to burnout" },
  rail_exit_speed: { label: "Speed off the rail or rod", meta: { unit: "m/s" }, step: 1 },
  landing_speed: { label: "Landing speed", meta: { unit: "m/s" }, step: 0.1 },
  max_acceleration: { label: "Largest acceleration", meta: { unit: "m/s^2", display_unit: "g", display_scale: 1 / G }, step: G },
  max_mach: { label: "Top Mach number", meta: {}, step: 0.01 },
  thrust_to_weight: { label: "Thrust to weight", meta: {}, step: 0.1, hint: "Average thrust over weight on the pad" },
  mass: { label: "Liftoff mass", meta: { unit: "kg", display_unit: "g", display_scale: 1000 }, step: 0.01, hint: "With the motor" },
  length: { label: "Length", meta: { unit: "m", display_unit: "mm", display_scale: 1000 }, step: 0.01 },
};

export const metricText = (metric: Metric, value: number | null | undefined, digits = 4): string => formatQuantity(value, METRICS[metric].meta, digits);

interface ObjectiveInfo {
  label: string;
  metric: Metric;
  /** A larger and a smaller value than before: "54 m higher". */
  more: string;
  less: string;
  /** What a better value does to the rocket, with the difference in place of the star. */
  gain: string;
}

/** What each goal is about; mirrors OBJECTIVES in ember_sim/optimize/design.py. */
export const OBJECTIVES: Record<Objective, ObjectiveInfo> = {
  maximize_apogee: { label: "Highest apogee", metric: "apogee", more: "higher", less: "lower", gain: "take it * higher" },
  target_apogee: { label: "A certain apogee", metric: "apogee", more: "higher", less: "lower", gain: "take it * closer to the target" },
  minimize_mass: { label: "Lightest rocket", metric: "mass", more: "heavier", less: "lighter", gain: "make it * lighter" },
  minimize_drift: { label: "Least drift", metric: "drift", more: "more drift", less: "less drift", gain: "land it * closer to the pad" },
  maximize_wind: { label: "Strongest wind it withstands", metric: "wind_limit", more: "more wind", less: "less wind", gain: "let it withstand * more" },
};

// --- limits -----------------------------------------------------------------------------------------------

/** A limit that can be set. */
export interface LimitKind {
  /** Under which its setting is kept. */
  key: string;
  metric: DesignConstraint["metric"];
  side: Side;
  label: string;
  /** To start with, SI: common advice, or what the rocket has now where there is none. */
  first: (now: Analysis | null, steered: boolean) => number | null | undefined;
  hint: string;
}

const limit = (metric: DesignConstraint["metric"], side: Side, label: string, first: LimitKind["first"], hint: string): LimitKind => ({ key: `${metric}.${side}`, metric, side, label, first, hint });

/**
 * In the order in which the form shows them, but for {@link STEERED}. A steered rocket may be unstable. How much of that its gimbal
 * can take depends on the rocket, so there the limit starts where the rocket is now.
 */
export const LIMITS: LimitKind[] = [
  limit("min_stability", "low", "Stability", (now, steered) => (steered ? now?.stability.loaded : 1.5), "How far the CG lies ahead of the CP, in diameters, at every instant from leaving the rail or rod to burnout. One to two are usual. A rocket with a gimbal can fly with less than zero"),
  limit("rail_exit_speed", "low", "Speed off the rail or rod", () => 15, "Fins need air flowing past them to steer. 15 m/s is a common rule"),
  limit("max_acceleration", "high", "Acceleration", () => 16 * G, "What everything on board has to stand. Common accelerometers reach 16 g"),
  limit("landing_speed", "high", "Landing speed", () => 6, "4 to 6 m/s are usual for a rocket that shall fly again"),
  limit("max_stability", "high", "Stability", () => 3, "A rocket that is too stable turns into the wind"),
  limit("thrust_to_weight", "low", "Thrust to weight", (_, steered) => (steered ? 1.5 : 5), "Average thrust over weight on the pad. 5 is a common rule for rockets that nothing steers"),
  limit("max_mach", "high", "Mach number", () => 0.8, "Beyond, the drag rises steeply"),
  limit("wind_limit", "low", "Wind it withstands", () => 9, `${METRICS.wind_limit.hint}. In more than 9 m/s nobody should launch`),
  limit("nozzle_use", "high", "Nozzle travel used", () => 0.5, METRICS.nozzle_use.hint!),
  limit("max_tilt", "high", "Tilt", () => 5 * RAD, METRICS.max_tilt.hint!),
  limit("apogee", "low", "Apogee", () => null, METRICS.apogee.hint!),
  limit("mass", "high", "Liftoff mass", (now) => now?.mass.total, "With the motor"),
  limit("length", "high", "Length", (now) => now?.length, "To fit a box, or a rule of a contest"),
];

/** Shown at once; the others are asked for less often. */
export const COMMON_LIMITS = 4;

/** What comes first for a rocket that stands or falls with its gimbal. */
export const STEERED = ["wind_limit.low", "nozzle_use.high", "apogee.low"];

export const sideText = (side: Side): string => (side === "low" ? "at least" : "at most");
