import type { Dispersion, VehicleSpec } from "../../../api/specs";
import type { ParameterInfo, RunInfo } from "../../../api/types";
import { isOfTheDay } from "../../../domain/parameters";
import type { Calibration } from "../../calibrate/calibration";
import { corrections } from "../../calibrate/result/takeover";
import { asSeenFrom, isLeft } from "../../calibrate/result/vehicle";

/** Those `runs` that have found something about the rocket itself and not only about the day of a flight; see _summary in ember_sim/sysid/calibrate.py. */
export const calibrationsOf = (vehicle: string, runs: readonly RunInfo[], parameters: readonly ParameterInfo[]): RunInfo[] =>
  runs.filter(({ kind, vehicle: about, summary }) => {
    const { dispersions = {} } = summary as { dispersions?: Record<string, Dispersion> };
    return kind === "calibrate" && about === vehicle && parameters.some((p) => dispersions[p.name] && !isOfTheDay(p));
  });

/** What differs from the vehicle in every flight: all that a calibration has found and that does not stand in the vehicle yet. */
export const correctionsFor = (vehicle: VehicleSpec, result: Pick<Calibration, "parameters" | "vehicle">, parameters: readonly ParameterInfo[]): Record<string, Dispersion> =>
  corrections(asSeenFrom(vehicle, result).filter(isLeft), parameters);
