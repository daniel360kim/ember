import type { VehicleSpec } from "../../../api/specs";
import { same } from "../../../lib/diff";
import { getIn, setIn } from "../../../lib/path";
import type { Calibration, ParameterEstimate, VehicleChange } from "../calibration";
import { lasting } from "./takeover";

/** What was found, in the vehicle that is open. What has to stand there comes from the server. */

const stands = (vehicle: VehicleSpec, { path, value }: VehicleChange): boolean => same(getIn(vehicle, path.split(".")), value);

/** What the vehicle does not have yet. */
export const missingIn = (vehicle: VehicleSpec, changes: readonly VehicleChange[]): VehicleChange[] => changes.filter((change) => !stands(vehicle, change));

/** The vehicle with these changes; null if some of its parts are not there any more. */
export function withChanges(vehicle: VehicleSpec, changes: readonly VehicleChange[]): VehicleSpec | null {
  const places = changes.map(({ path, value }) => ({ path: path.split("."), value }));
  if (places.some(({ path }) => !getIn(vehicle, path.slice(0, -1)))) return null;
  return places.reduce((spec, { path, value }) => setIn(spec, path, value), vehicle);
}

/** What was found about the rocket, relative to the vehicle as it is now. */
export const asSeenFrom = (vehicle: VehicleSpec, { parameters, vehicle: changes }: Pick<Calibration, "parameters" | "vehicle">): ParameterEstimate[] =>
  lasting(parameters).map((e) => relativeTo(vehicle, changes ?? [], e)); // older results do not name changes

/** Whether flights still have to be corrected by it. */
export const isLeft = ({ value, usual }: Pick<ParameterEstimate, "value" | "usual">): boolean => value !== usual;

/** An estimate relative to the vehicle as it is now. Once it stands there, nothing is left to correct, but it is as uncertain as it was. */
export function relativeTo(vehicle: VehicleSpec, changes: readonly VehicleChange[], estimate: ParameterEstimate): ParameterEstimate {
  const own = changes.filter(({ parameters }) => parameters.includes(estimate.parameter));
  if (own.length === 0 || missingIn(vehicle, own).length > 0) return estimate;
  const { unit, usual, value, deviation } = estimate;
  return { ...estimate, value: usual, deviation: unit === "x" ? deviation / value : deviation };
}
