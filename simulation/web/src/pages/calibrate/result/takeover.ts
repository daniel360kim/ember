import type { Dispersion, VehicleSpec } from "../../../api/specs";
import type { ParameterInfo } from "../../../api/types";
import { typicalDispersions } from "../../../domain/parameters";
import { FLIGHTS, variableGroups, type Mission } from "../../fly/setup/mission";
import type { ParameterEstimate } from "../calibration";

/** What was found, in the form in which flights take it. */

/** What says something about the rocket and not only about that day. */
export const lasting = (estimates: readonly ParameterEstimate[]): ParameterEstimate[] => estimates.filter((e) => !e.of_the_day);

const round = (value: number): number => Number(value.toPrecision(6));

/** The values of a parameter by component. Those that were not estimated get `other`. */
function components(estimates: readonly ParameterEstimate[], { name, size }: ParameterInfo, value: (e: ParameterEstimate) => number, other: number): number | number[] {
  const of = (i: number) => estimates.find((e) => e.parameter === name && e.component === i);
  const values = Array.from({ length: size }, (_, i) => round(of(i) ? value(of(i)!) : other));
  return size === 1 ? values[0]! : values;
}

/** Every flight is corrected by what was found, also the first one. */
export function corrections(estimates: readonly ParameterEstimate[], parameters: readonly ParameterInfo[]): Record<string, Dispersion> {
  const kept = lasting(estimates);
  return Object.fromEntries(parameters.filter((p) => kept.some((e) => e.parameter === p.name)).map((p): [string, Dispersion] => [p.name, { distribution: "fixed", low: components(kept, p, (e) => e.value, p.nominal), high: null }]));
}

/** Every flight draws from what the log leaves open: around the value found, by the uncertainty left. Limits are two standard deviations away. */
export function remainders(estimates: readonly ParameterEstimate[], parameters: readonly ParameterInfo[]): Record<string, Dispersion> {
  const kept = lasting(estimates);
  return Object.fromEntries(parameters.filter((p) => kept.some((e) => e.parameter === p.name)).map((p): [string, Dispersion] => {
    const [low, high] = p.spread ?? [p.nominal, p.nominal];
    return [p.name, { distribution: "normal", low: components(kept, p, (e) => e.value - 2 * e.deviation, low), high: components(kept, p, (e) => e.value + 2 * e.deviation, high) }];
  }));
}

/** A mission with what was found: one flight that is corrected by it, or a batch that varies around it. All else varies as usual, or as was set. */
export function missionWith(mission: Mission, vehicle: VehicleSpec, found: Record<string, Dispersion>, parameters: readonly ParameterInfo[], batch: boolean): Mission {
  const groups = variableGroups(mission, vehicle);
  const others = mission.flights > 1 && Object.keys(mission.dispersions.parameters).length > 0 ? mission.dispersions.parameters : typicalDispersions(parameters.filter((p) => groups.includes(p.group)));
  return { ...mission, name: "", flights: batch ? Math.max(mission.flights, FLIGHTS) : 1, dispersions: { enabled: true, parameters: { ...others, ...found } } };
}
