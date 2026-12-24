import type { ControllerType } from "../../../domain/controllers";
import { CONTROL_LABELS, CONTROLLERS } from "../../../domain/controllers";
import { humanize } from "../../../lib/format";

/** Names of the settings of controllers on this page, by "Model.field" or "field". */
export const LABELS: Record<string, string> = {
  ...CONTROL_LABELS, "IndiSpec.attitude_bandwidth": "Attitude loop", "IndiSpec.rate_bandwidth": "Rate loop", "IndiSpec.filter_hz": "Filter", integral_max_deg_s: "Sum allowed",
};

/** "Kp, on tilt", or in short "Kp". */
export function fieldName(type: ControllerType, field: string, short = false): string {
  const name = LABELS[`${CONTROLLERS[type].model}.${field}`] ?? LABELS[field] ?? humanize(field);
  return short ? name.replace(/,.*/, "") : name;
}
