import type { Dispersion, VehicleSpec } from "../../../api/specs";
import type { ParameterInfo } from "../../../api/types";
import { fixed, usualDispersions } from "../../../domain/parameters";
import { same } from "../../../lib/diff";
import { FLIGHTS, variableGroups, varies, type Mission } from "../../fly/setup/mission";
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

/** Whether flights have to be corrected by it. What is as usual may vary in a batch. */
export const isLeft = ({ value, usual }: Pick<ParameterEstimate, "value" | "usual">): boolean => value !== usual;

/** Every flight is corrected by what was found, also the first one. */
export function corrections(estimates: readonly ParameterEstimate[], parameters: readonly ParameterInfo[]): Record<string, Dispersion> {
  const kept = lasting(estimates).filter(isLeft);
  return Object.fromEntries(parameters.filter((p) => kept.some((e) => e.parameter === p.name)).map((p) => [p.name, fixed(components(kept, p, (e) => e.value, p.nominal))]));
}

/** Every flight draws from what the log leaves open: around the value found, by the uncertainty left. Limits are two standard deviations away. The nominal flight is only corrected. */
export function remainders(estimates: readonly ParameterEstimate[], parameters: readonly ParameterInfo[]): Record<string, Dispersion> {
  const [kept, corrected] = [lasting(estimates), corrections(estimates, parameters)];
  return Object.fromEntries(parameters.filter((p) => kept.some((e) => e.parameter === p.name)).map((p): [string, Dispersion] => {
    const [low, high] = p.spread;
    return [p.name, { distribution: "normal", low: components(kept, p, (e) => e.value - 2 * e.deviation, low), high: components(kept, p, (e) => e.value + 2 * e.deviation, high), nominal: corrected[p.name]?.low ?? null }];
  }));
}

/** A mission with what was found: one flight that is corrected by it, or a batch that varies around it. All else varies as usual, or as was set. */
export function missionWith(mission: Mission, vehicle: VehicleSpec, found: Record<string, Dispersion>, parameters: readonly ParameterInfo[], batch: boolean): Mission {
  const others = mission.flights > 1 && varies(mission) ? mission.dispersions : usualDispersions(parameters, variableGroups(mission, vehicle));
  return { ...mission, name: "", flights: batch ? Math.max(mission.flights, FLIGHTS) : 1, dispersions: { enabled: true, parameters: { ...others!.parameters, ...found } } };
}

/** The same mission without what this page has put into it, for a vehicle that has it already. Nothing counts twice then. */
export function withoutCorrections(mission: Mission, found: readonly Record<string, Dispersion>[]): Mission {
  const given = Object.entries(mission.dispersions?.parameters ?? {});
  const left = given.filter(([name, dispersion]) => !found.some((values) => name in values && same(values[name], dispersion)));
  return left.length === given.length ? mission : { ...mission, dispersions: { ...mission.dispersions!, parameters: Object.fromEntries(left) } };
}
