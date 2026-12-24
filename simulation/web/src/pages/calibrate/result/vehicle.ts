import type { VehicleSpec } from "../../../api/specs";
import { same } from "../../../lib/diff";
import { getIn, setIn } from "../../../lib/path";
import type { Calibration, ParameterEstimate, VehicleChange } from "../calibration";
import { lasting } from "./takeover";

/** What was found, in the vehicle that is open. What has to stand there comes from the server. */

const has = (vehicle: VehicleSpec, { path }: VehicleChange, value: unknown): boolean => same(getIn(vehicle, path.split(".")), value);

/** What the vehicle does not have yet. */
export const missingIn = (vehicle: VehicleSpec, changes: readonly VehicleChange[]): VehicleChange[] => changes.filter((change) => !has(vehicle, change, change.value));

/** The vehicle with these changes; null if some of its parts are not there any more. */
export function withChanges(vehicle: VehicleSpec, changes: readonly VehicleChange[]): VehicleSpec | null {
  const places = changes.map(({ path, value }) => ({ path: path.split("."), value }));
  if (places.some(({ path }) => !getIn(vehicle, path.slice(0, -1)))) return null;
  return places.reduce((spec, { path, value }) => setIn(spec, path, value), vehicle);
}

type Found = Pick<Calibration, "parameters" | "vehicle">;

const about = (changes: readonly VehicleChange[], { parameter }: Pick<ParameterEstimate, "parameter">): VehicleChange[] => changes.filter(({ parameters }) => parameters.includes(parameter));

/** What was found about the rocket, relative to the vehicle as it is now, without what is outdated. */
export function asSeenFrom(vehicle: VehicleSpec, { parameters, vehicle: changes = [] }: Found): ParameterEstimate[] { // older results do not name changes
  return lasting(parameters).filter((e) => !isOutdated(vehicle, changes, e)).map((e) => relativeTo(vehicle, changes, e));
}

/**
 * Whether the vehicle says something else about a parameter by now than it did for the calibration, and something else than that has found. A later
 * calibration does that, or another motor. What was found is relative to what stood there, so nobody can tell what is left to correct.
 */
export function isOutdated(vehicle: VehicleSpec, changes: readonly VehicleChange[], estimate: Pick<ParameterEstimate, "parameter">): boolean {
  const own = about(changes, estimate);
  return missingIn(vehicle, own).length > 0 && own.some((change) => change.before !== undefined && !has(vehicle, change, change.before));
}

/** An estimate relative to the vehicle as it is now. Once it stands there, nothing is left to correct, but it is as uncertain as it was. */
function relativeTo(vehicle: VehicleSpec, changes: readonly VehicleChange[], estimate: ParameterEstimate): ParameterEstimate {
  const own = about(changes, estimate);
  if (own.length === 0 || missingIn(vehicle, own).length > 0) return estimate;
  const { unit, usual, value, deviation } = estimate;
  return { ...estimate, value: usual, deviation: unit === "x" ? deviation / value : deviation };
}
