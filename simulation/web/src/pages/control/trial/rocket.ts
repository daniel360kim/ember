import type { Dispersion, VehicleSpec } from "../../../api/specs";
import type { ParameterInfo, RunInfo } from "../../../api/types";
import { correctionText, isOfTheDay, parameterLabel } from "../../../domain/parameters";
import type { Calibration } from "../../calibrate/calibration";
import { corrections, lasting } from "../../calibrate/result/takeover";
import { asSeenFrom, isOutdated } from "../../calibrate/result/vehicle";
import { listed } from "../../calibrate/words";

type Found = Pick<Calibration, "parameters" | "vehicle">;

/** Those `runs` that have found something about the rocket itself and not only about the day of a flight; see _summary in ember_sim/sysid/calibrate.py. */
export const calibrationsOf = (vehicle: string, runs: readonly RunInfo[], parameters: readonly ParameterInfo[]): RunInfo[] =>
  runs.filter(({ kind, vehicle: about, summary }) => {
    const { dispersions = {} } = summary as { dispersions?: Record<string, Dispersion> };
    return kind === "calibrate" && about === vehicle && parameters.some((p) => dispersions[p.name] && !isOfTheDay(p));
  });

/** What differs from the vehicle in every flight: all that a calibration has found and that does not stand in the vehicle yet. */
export const correctionsFor = (vehicle: VehicleSpec, result: Found, parameters: readonly ParameterInfo[]): Record<string, Dispersion> => corrections(asSeenFrom(vehicle, result), parameters);

/** The same in a sentence or two, with what is left out. */
export function differences(vehicle: VehicleSpec, result: Found, parameters: readonly ParameterInfo[]): string {
  const values = correctionsFor(vehicle, result, parameters);
  const texts = parameters.filter((p) => values[p.name]).map((p) => correctionText(p, values[p.name]!.low));
  const outdated = [...new Set(lasting(result.parameters).filter((e) => isOutdated(vehicle, result.vehicle ?? [], e)).map((e) => parameterLabel(e.parameter).toLowerCase()))];
  return [
    ...(texts.length > 0 ? [`${texts.join("; ")}, as this calibration has found.`] : outdated.length === 0 ? ["The file has all that this calibration has found."] : []),
    ...(outdated.length > 0 ? [`Without ${listed(outdated)}: the file says something else there by now than it did for this calibration.`] : []),
  ].join(" ");
}
