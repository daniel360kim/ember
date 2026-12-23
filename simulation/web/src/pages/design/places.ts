import type { MotorMount, VehicleSpec } from "../../api/specs";
import type { BodyComponent, Part } from "../../api/types";
import { getIn } from "../../lib/path";
import { componentNames } from "../../state/components";

/**
 * Every node of the component tree has a dotted path into the vehicle, the same that
 * validation errors use: "" is the vehicle, "stages.0" a stage, "stages.0.body.1" and
 * "stages.0.parts.2" components, "stages.0.motors.0" a motor mount, "stages.0.motors.0.gimbal"
 * its gimbal, "stages.0.cad" a CAD model and "stages.0.cad.parts.NAME" one part of it.
 */
export type PlaceKind = "vehicle" | "stage" | "body" | "part" | "motor" | "gimbal" | "cad" | "cad_part";

export interface Place {
  kind: PlaceKind;
  stage: number;
  /** Position in the list of its stage; for a stage, in the vehicle. */
  index: number;
  /** Name of a CAD part. */
  name: string;
}

export type Component = BodyComponent | Part | MotorMount;

const PATTERN = /^stages\.(\d+)(?:\.(body|parts|motors)\.(\d+)(\.gimbal)?|\.cad(\.parts\.(.+))?)?$/s;
const KINDS = { body: "body", parts: "part", motors: "motor" } as const;

export function placeOf(path: string): Place {
  const [match, stage, list, index, gimbal, cadPart, name] = PATTERN.exec(path) ?? [];
  if (!match) return { kind: "vehicle", stage: 0, index: 0, name: "" };
  const at = Number(stage);
  if (list) return { kind: gimbal ? "gimbal" : KINDS[list as keyof typeof KINDS], stage: at, index: Number(index), name: "" };
  if (match.includes(".cad")) return { kind: cadPart ? "cad_part" : "cad", stage: at, index: 0, name: name ?? "" };
  return { kind: "stage", stage: at, index: at, name: "" };
}

export const stagePath = (stage: number): string => `stages.${stage}`;

/** Whether the vehicle has something at this path. A part of a CAD model is taken on trust: only its file knows. */
function exists(spec: VehicleSpec, path: string): boolean {
  const { kind, stage } = placeOf(path);
  if (kind === "cad_part") return Boolean(spec.stages[stage]?.cad);
  return path === "" || Boolean(getIn(spec, path.split(".")));
}

export const componentAt = (spec: VehicleSpec, path: string): Component | null =>
  ["body", "part", "motor"].includes(placeOf(path).kind) ? ((getIn(spec, path.split(".")) as Component | undefined) ?? null) : null;

/** The closest node that contains a path: "stages.0.parts.2" for an error at "stages.0.parts.2.trigger.delay". */
export function nodeOf(spec: VehicleSpec, path: string): string {
  const keys = path.split(".");
  for (let n = keys.length; n > 0; n--) {
    const candidate = keys.slice(0, n).join(".");
    if (placeOf(candidate).kind !== "vehicle" && placeOf(candidate).kind !== "cad_part" && exists(spec, candidate)) return candidate;
  }
  return "";
}

/** Where the selection goes when its component disappears. */
export function parentOf(path: string): string {
  const { kind, stage, index } = placeOf(path);
  if (kind === "vehicle" || kind === "stage") return "";
  if (kind === "gimbal") return `stages.${stage}.motors.${index}`;
  if (kind === "cad_part") return `stages.${stage}.cad`;
  return stagePath(stage);
}

/**
 * Follows a component through a change of the vehicle that did not come from this page, such
 * as an undo. It is recognised by its name; one that was renamed is still at its place.
 */
export function follow(spec: VehicleSpec, path: string, name: string | null): string {
  const here = componentAt(spec, path);
  if (name === null || here?.name === name) return settle(spec, path);
  const { stage } = placeOf(path);
  const { body = [], parts = [], motors = [] } = spec.stages[stage] ?? {};
  for (const [list, components] of Object.entries({ body, parts, motors })) {
    const index = components.findIndex((c) => c.name === name);
    if (index >= 0) return `stages.${stage}.${list}.${index}`;
  }
  return settle(spec, path);
}

/** The path itself, or the closest one above it that exists. */
export function settle(spec: VehicleSpec, path: string): string {
  let at = path;
  while (!exists(spec, at)) at = parentOf(at);
  return at;
}

/** The name under which the server lists a component in meshes, stations and masses; null for things without one. */
export function serverName(spec: VehicleSpec, path: string): string | null {
  const { kind, stage, index, name } = placeOf(path);
  if (kind === "cad_part") return cadNames(spec, stage, [name]).get(name)!;
  const component = componentAt(spec, kind === "gimbal" ? `stages.${stage}.motors.${index}` : path);
  return component ? componentNames(spec)[stage]![component.name]! : null;
}

/** The other way round. `cadParts` holds the part names of every CAD stage. */
export function pathOfName(spec: VehicleSpec, wanted: string, cadParts: readonly (readonly string[])[] = []): string | null {
  const names = componentNames(spec);
  for (const [s, stage] of spec.stages.entries()) {
    for (const list of ["body", "parts", "motors"] as const) {
      const index = stage[list].findIndex((c) => names[s]![c.name] === wanted);
      if (index >= 0) return `stages.${s}.${list}.${index}`;
    }
    for (const [name, unique] of cadNames(spec, s, cadParts[s] ?? [])) if (unique === wanted) return `stages.${s}.cad.parts.${name}`;
  }
  return null;
}

/** Vehicle-wide names of the parts of a CAD model, as ember_sim.geometry gives them: components of the vehicle keep theirs. */
export function cadNames(spec: VehicleSpec, stage: number, parts: readonly string[]): Map<string, string> {
  const taken = new Set(componentNames(spec).flatMap((names) => Object.values(names)));
  return new Map(parts.map((part) => [part, taken.has(part) ? `${spec.stages[stage]?.name}/${part}` : part]));
}

/** Path of the motor mount that is meant when nobody names one: the selected one, else one of the same stage, else the first that burns. */
export function mountNear(spec: VehicleSpec, path: string): string | null {
  const { kind, stage, index } = placeOf(path);
  if (kind === "motor" || kind === "gimbal") return `${stagePath(stage)}.motors.${index}`;
  const has = (s: number) => spec.stages[s]!.motors.length > 0;
  const at = kind !== "vehicle" && has(stage) ? stage : spec.stages.findLastIndex((_, s) => has(s));
  return at < 0 ? null : `${stagePath(at)}.motors.0`;
}

/** What a node is called outside the tree. */
export function nameOf(spec: VehicleSpec, path: string): string {
  const { kind, stage, index, name } = placeOf(path);
  if (kind === "vehicle") return spec.name;
  if (kind === "stage") return spec.stages[stage]!.name;
  if (kind === "gimbal") return `the gimbal of ${spec.stages[stage]!.motors[index]!.name}`;
  if (kind === "cad") return "the CAD model";
  return kind === "cad_part" ? name : (componentAt(spec, path)?.name ?? "");
}
