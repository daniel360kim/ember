import type { CadModel, VehicleSpec } from "../../api/specs";
import type { Analysis, CadPart } from "../../api/types";
import { serverName, stagePath } from "./places";

interface PartChange {
  used?: boolean;
  /** Null: that of the model. */
  material?: CadModel["default_material"] | null;
  /** Null: computed from volume and material. */
  mass?: number | null;
}

/** Copies of a part are called "fin", "fin 2", "fin 3". What is said about the first holds for all that have nothing said about themselves. */
const original = (name: string): string => name.replace(/ \d+$/, "");

const without = <T>(table: Record<string, T>, name: string): Record<string, T> => Object.fromEntries(Object.entries(table).filter(([key]) => key !== name));

/** Changes what is known about one part of a CAD model. */
export function setPart(model: CadModel, name: string, { used, material, mass }: PartChange): CadModel {
  const next = { ...model };
  if (used !== undefined) next.ignore_parts = used ? model.ignore_parts.filter((p) => p !== name && p !== original(name)) : [...new Set([...model.ignore_parts, name])];
  if (material !== undefined) next.part_materials = material === null ? without(model.part_materials, name) : { ...model.part_materials, [name]: material };
  if (mass !== undefined) next.part_masses = mass === null ? without(model.part_masses, name) : { ...model.part_masses, [name]: mass };
  return next;
}

/** A part as the server described it last; without a mass when it was left out. Its material is empty when its mass was given. */
export type KnownPart = Pick<CadPart, "name"> & Partial<CadPart>;

/** Whether a part counts. While the server is still reading, that follows from the settings. */
export function isUsed(model: CadModel, part: KnownPart, reading: boolean): boolean {
  if (model.ignore_parts.includes(part.name)) return false;
  return reading ? !model.ignore_parts.includes(original(part.name)) : part.mass !== undefined;
}

export const materialName = (material: CadModel["default_material"]): string => (typeof material === "string" ? material : material.name);

/** Material of a part that has none of its own: that of the part it is a copy of or of the assembly around it, else that of the model. */
export function inheritedMaterial(model: CadModel, part: KnownPart): string {
  const first = model.part_materials[original(part.name)];
  if (first !== undefined && original(part.name) !== part.name) return materialName(first);
  return part.material && !(part.name in model.part_materials) ? part.material : materialName(model.default_material);
}

/** Whether the mass of a part was given for the part it is a copy of or for the assembly around it. */
export const isWeighedElsewhere = (model: CadModel, part: KnownPart): boolean => part.material === "" && !(part.name in model.part_masses);

export const NOSE_DIRECTIONS = [{ value: "auto", label: "Detect it" }, ...["+x", "-x", "+y", "-y", "+z", "-z"].map((d) => ({ value: d, label: `${d} of the file` }))] as { value: CadModel["nose_direction"]; label: string }[];

/** Metres per unit, as text for a list of choices; empty leaves it to the file. */
export const CAD_UNITS = [{ value: "", label: "As the file says" }, { value: "0.001", label: "Millimetres" }, { value: "0.01", label: "Centimetres" }, { value: "0.0254", label: "Inches" }, { value: "1", label: "Metres" }];

export const unitOf = (scale: number | null): string => (scale === null ? "" : String(scale));

/**
 * Takes a CAD model in place of the body components of a stage. Its parts, motors and settings
 * stay, and every part stays at its distance from the tail.
 */
export function asBody(spec: VehicleSpec, stage: number, cad: CadModel, analysis: Analysis | null): VehicleSpec {
  const old = spec.stages[stage]!;
  const at = (list: string, i: number) => analysis?.stations[serverName(spec, `${stagePath(stage)}.${list}.${i}`) ?? ""]?.[0];
  const tail = old.body.length ? at("body", old.body.length - 1) : 0;
  const parts = old.parts.map((part, i) => {
    const aft = at("parts", i);
    const placement = aft === undefined || tail === undefined || old.cad ? part.placement : { anchor: "aft" as const, offset: Math.round((aft - tail) * 1e5) / 1e5 };
    return { ...part, parent: null, placement };
  });
  return { ...spec, stages: spec.stages.map((s, i) => (i === stage ? { ...old, body: [], cad, parts } : s)) };
}
