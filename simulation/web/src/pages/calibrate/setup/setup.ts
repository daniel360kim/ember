import type { CalibrationSpec, EnvironmentSpec, LaunchSpec } from "../../../api/specs";
import type { LogReading } from "../../../api/types";
import { USUAL_NAME } from "../../../domain/Presets";
import { equal } from "../../../lib/equal";
import type { Setup as FlightSetup } from "../../fly/page";
import type { LogSettings } from "../page";

/** From a log and what is known about its day to a calibration. */

/** Weather and launch of a day. */
export interface Day {
  environment: EnvironmentSpec;
  launch: LaunchSpec;
}

/**
 * What is taken for the day of the flight until somebody says more: site, guide and weather as set on the Fly page. The breeze that
 * this page starts with is made up, and so is the lean into it. Then still air is the better guess. Gusts are never those of the day.
 */
export function firstDay({ mission, origin }: FlightSetup): Day {
  const { environment, launch } = mission;
  const untouched = origin.name === USUAL_NAME && equal(environment, origin.mission.environment) && equal(launch, origin.mission.launch);
  const calm = { ...environment, gusts: [], turbulence: { ...environment.turbulence, model: "none" as const } };
  if (launch.mode === "free") return { environment: calm, launch: { ...launch, mode: "rail", height: 0 } };
  if (!untouched) return { environment: calm, launch };
  return { environment: { ...calm, wind: { ...environment.wind, model: "none", speed: 0 } }, launch: { ...launch, elevation_deg: 90 } };
}

/** The end of time, for a fit of the whole record; the default of CalibrationSpec. */
const FOREVER = 1e9;

/** `parameters`: chosen or proposed. */
export function configOf(log: Pick<LogReading, "path">, settings: LogSettings, day: Day, parameters: string[], suggestion: string): Omit<CalibrationSpec, "vehicle" | "iterations"> {
  return {
    name: settings.name.trim() || suggestion, environment: day.environment, launch: day.launch, log: log.path, columns: settings.how.columns, scales: settings.how.scales, time_offset: settings.how.time_offset,
    window: [0, settings.until ?? FOREVER], parameters, prior_strength: settings.strength,
  };
}

/** Name of a run while nobody has given it one: "flight 3". */
export const suggestedName = (log: string): string => log.replace(/\.[^.]*$/, "");

/** What the settings of an earlier calibration say about its log. */
export const settingsFrom = ({ columns, scales, time_offset, environment, launch, parameters, window: [, end], prior_strength }: CalibrationSpec): Partial<LogSettings> => ({
  how: { columns, scales, time_offset }, environment, launch, parameters, until: end >= FOREVER ? null : end, strength: prior_strength, name: "",
});

/** Id of a log from its path in a stored configuration. */
export const logId = (path: string): string => path.split(/[/\\]/).at(-1)!;

/** Why a calibration cannot start. */
export function problemOf(log: LogReading | null, parameters: readonly string[]): string | null {
  if (!log) return "Open a flight log first";
  if (log.problem) return log.problem.key === "launch" ? "Set when the rocket left, or correct the columns" : "The log cannot be read yet";
  return parameters.length === 0 ? "Choose something to estimate" : null;
}
