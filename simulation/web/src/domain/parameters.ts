import type { ParameterInfo } from "../api/types";
import { humanize } from "../lib/format";
import type { UnitMeta } from "../lib/units";

/** Units people think in; the registry of episode parameters lists only the stored ones. */
const DISPLAY: Record<string, UnitMeta> = {
  m: { unit: "m", display_unit: "mm", display_scale: 1000 },
  rad: { unit: "rad", display_unit: "deg", display_scale: 180 / Math.PI },
  "rad/s": { unit: "rad/s", display_unit: "deg/s", display_scale: 180 / Math.PI },
};

export const parameterUnit = (parameter: Pick<ParameterInfo, "unit">): UnitMeta => DISPLAY[parameter.unit] ?? { unit: parameter.unit };

const GROUPS: Record<string, string> = { motor: "Motor", gimbal: "Gimbal", mass: "Mass", aero: "Aerodynamics", air: "Atmosphere", launch: "Launch", recovery: "Recovery", sensor: "Sensors" };

export const parameterGroup = (group: string): string => GROUPS[group] ?? humanize(group);

/** Parameters by group, in the order of the registry. */
export function parametersByGroup(parameters: readonly ParameterInfo[]): [string, ParameterInfo[]][] {
  const groups = new Map<string, ParameterInfo[]>();
  for (const p of parameters) groups.set(p.group, [...(groups.get(p.group) ?? []), p]);
  return [...groups];
}
