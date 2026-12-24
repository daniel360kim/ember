import type { DispersionSpec, EnvironmentSpec, LaunchSpec } from "../../api/specs";
import type { JsonSchema, ParameterInfo } from "../../api/types";
import { typicalDispersions } from "../../domain/parameters";
import { emptyValue, modelShape } from "../../form/schema";
import type { Design } from "./page";

/** The air, the start, and the differences between rockets, in which gains are searched and controllers compared. */
export interface Conditions {
  /** Steady wind 2 m above the ground, m/s, and how much it varies. */
  wind: number;
  turbulence: number;
  /** Length along which a vertical rail or rod guides the rocket, m; null for a pad without one. */
  rod: number | null;
  /** Null for everything that matters, over its usual spread. */
  dispersions: DispersionSpec | null;
}

/** The usual rod is 1.8 m long. */
export const FIRST_CONDITIONS: Conditions = { wind: 2.5, turbulence: 0.15, rod: 1.8, dispersions: null };

/** Groups of episode parameters that make a difference while a controller steers. Perfect knowledge has no sensor errors. */
export const groupsFor = ({ estimator }: Pick<Design, "estimator">): string[] => ["motor", "gimbal", "mass", "aero", "air", "launch", ...(estimator.type === "truth" ? [] : ["sensor"])];

export function dispersionsOf({ dispersions }: Conditions, design: Pick<Design, "estimator">, parameters: readonly ParameterInfo[]): DispersionSpec {
  const groups = groupsFor(design);
  return dispersions ?? { enabled: true, parameters: typicalDispersions(parameters.filter((p) => groups.includes(p.group))) };
}

/** `schema`: of any job. */
export function environmentOf({ wind, turbulence }: Conditions, schema: JsonSchema): EnvironmentSpec {
  const blank = emptyValue(modelShape(schema, "EnvironmentSpec")) as EnvironmentSpec;
  return {
    ...blank,
    wind: { ...blank.wind, model: wind > 0 ? "power_law" : "none", speed: wind },
    turbulence: { ...blank.turbulence, model: wind > 0 && turbulence > 0 ? "dryden" : "none", intensity: turbulence },
  };
}

/** `schema`: of any job. */
export function launchOf({ rod }: Conditions, schema: JsonSchema): LaunchSpec {
  const blank = emptyValue(modelShape(schema, "LaunchSpec")) as LaunchSpec;
  return rod ? { ...blank, mode: "rail", rail_length: rod } : { ...blank, mode: "pad" };
}

/** Those of an earlier job. The first searches knew no launch and started from a pad. */
export const conditionsOf = ({ environment: { wind, turbulence }, launch, dispersions }: { environment: EnvironmentSpec; launch?: LaunchSpec; dispersions: DispersionSpec }): Conditions => ({
  wind: wind.model === "none" ? 0 : wind.speed, turbulence: turbulence.model === "none" ? 0 : turbulence.intensity, rod: launch?.mode === "rail" ? launch.rail_length : null, dispersions,
});
