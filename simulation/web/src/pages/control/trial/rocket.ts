import type { Dispersion } from "../../../api/specs";
import type { ParameterInfo, RunInfo } from "../../../api/types";
import { isOfTheDay } from "../../../domain/parameters";

/** The vehicle on screen as a calibration has found it. */
export interface Calibrated {
  /** Of the calibration, and its name. */
  id: string;
  name: string;
  /** What differs from the file, in every flight. */
  corrections: Record<string, Dispersion>;
}

/** What `runs` have found about the rocket itself and not only about the day of a flight; see _summary in ember_sim/sysid/calibrate.py. */
export const calibrationsOf = (vehicle: string, runs: readonly RunInfo[], parameters: readonly ParameterInfo[]): Calibrated[] =>
  runs.flatMap(({ id, name, kind, vehicle: about, summary }) => {
    const { dispersions = {} } = summary as { dispersions?: Record<string, Dispersion> };
    const corrections = Object.fromEntries(parameters.flatMap((p) => (dispersions[p.name] && !isOfTheDay(p) ? [[p.name, dispersions[p.name]!]] : [])));
    return kind === "calibrate" && about === vehicle && Object.keys(corrections).length > 0 ? [{ id, name, corrections }] : [];
  });
