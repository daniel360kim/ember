import type { Gimbal, MotorMount, Stage, VehicleSpec } from "../../api/specs";
import type { BodyComponent, Part } from "../../api/types";
import { insertAt, moveItem, removeAt, setIn } from "../../lib/path";
import { componentAt, placeOf, stagePath } from "./places";
import { axialLength, placeInside, spanInside } from "./sizes";

/** Edits of the structure of a vehicle. Each returns the new vehicle and what to select in it. */
export interface Edit {
  spec: VehicleSpec;
  path: string;
}

const withStage = (spec: VehicleSpec, index: number, change: Partial<Stage>): VehicleSpec => setIn(spec, ["stages", index], { ...spec.stages[index]!, ...change });

/** `wanted`, or the first of "wanted 2", "wanted 3" that no component of the stage has. */
export function freeName(stage: Pick<Stage, "body" | "parts" | "motors">, wanted: string): string {
  const taken = new Set([...stage.body, ...stage.parts, ...stage.motors].map((c) => c.name));
  const base = wanted.replace(/ \d+$/, "");
  let name = wanted;
  for (let k = 2; taken.has(name); k++) name = `${base} ${k}`;
  return name;
}

/**
 * A part without a parent belongs to the aft-most body component. Before another one takes
 * that place, the parts have to say which one they mean, or they would move along.
 */
function pinned(stage: Stage): Part[] {
  const aft = stage.body.at(-1)?.name;
  return aft === undefined ? stage.parts : stage.parts.map((p) => (p.parent === null ? { ...p, parent: aft } : p));
}

/** Index of the body component a part belongs to; -1 when it names one that does not exist, or in a CAD model. */
export function hostOf(stage: Stage, part: Part): number {
  return part.parent === null ? stage.body.length - 1 : stage.body.findIndex((c) => c.name === part.parent);
}

// --- adding ----------------------------------------------------------------------------------

export function addBody(spec: VehicleSpec, stage: number, index: number, component: BodyComponent): Edit {
  const old = spec.stages[stage]!;
  const body = insertAt(old.body, index, { ...component, name: freeName(old, component.name) });
  return { spec: withStage(spec, stage, { body, parts: pinned(old) }), path: `stages.${stage}.body.${index}` };
}

export function addPart(spec: VehicleSpec, stage: number, part: Part): Edit {
  const old = spec.stages[stage]!;
  return { spec: withStage(spec, stage, { parts: [...old.parts, { ...part, name: freeName(old, part.name) }] }), path: `stages.${stage}.parts.${old.parts.length}` };
}

export function addMotor(spec: VehicleSpec, stage: number, mount: MotorMount): Edit {
  const old = spec.stages[stage]!;
  return { spec: withStage(spec, stage, { motors: [...old.motors, { ...mount, name: freeName(old, mount.name) }] }), path: `stages.${stage}.motors.${old.motors.length}` };
}

export function setGimbal(spec: VehicleSpec, mountPath: string, gimbal: Gimbal | null): Edit {
  return { spec: setIn(spec, [...mountPath.split("."), "gimbal"], gimbal), path: gimbal ? `${mountPath}.gimbal` : mountPath };
}

/** A stage under the others. */
export function addStage(spec: VehicleSpec, stage: Stage): Edit {
  const names = new Set(spec.stages.map((s) => s.name));
  let name = stage.name;
  for (let k = 2; names.has(name); k++) name = `${stage.name} ${k}`;
  return { spec: { ...spec, stages: [...spec.stages, { ...stage, name }] }, path: stagePath(spec.stages.length) };
}

// --- removing and copying -----------------------------------------------------------------------

/** Why something has to stay, or null when it can go. */
export function whyKept(spec: VehicleSpec, path: string): string | null {
  const { kind, stage } = placeOf(path);
  switch (kind) {
    case "vehicle":
    case "cad_part":
      return "This cannot be removed";
    case "stage":
      return spec.stages.length === 1 ? "A vehicle needs at least one stage" : null;
    case "cad":
      return "A stage needs a body. Remove the stage, or import another file instead";
    case "body":
      return spec.stages[stage]!.body.length === 1 ? "A stage needs at least one body component" : null;
    default:
      return null;
  }
}

/** Removes a node and what belongs to it. */
export function remove(spec: VehicleSpec, path: string): Edit {
  const { kind, stage, index } = placeOf(path);
  const parent = stagePath(stage);
  if (kind === "stage") return { spec: { ...spec, stages: removeAt(spec.stages, index) }, path: "" };
  if (kind === "gimbal") return setGimbal(spec, `${parent}.motors.${index}`, null);
  const old = spec.stages[stage]!;
  if (kind === "part") return { spec: withStage(spec, stage, { parts: removeAt(old.parts, index) }), path: hostPath(old, stage, index) };
  if (kind === "motor") return { spec: forgetMount(withStage(spec, stage, { motors: removeAt(old.motors, index) }), old.motors[index]!.name), path: parent };
  const parts = pinned(old).filter((p) => p.parent !== old.body[index]!.name);
  const body = removeAt(old.body, index);
  return { spec: withStage(spec, stage, { body, parts }), path: `${parent}.body.${Math.min(index, body.length - 1)}` };
}

const hostPath = (stage: Stage, at: number, part: number): string => {
  const host = hostOf(stage, stage.parts[part]!);
  return host >= 0 ? `stages.${at}.body.${host}` : stage.cad ? `stages.${at}.cad` : stagePath(at);
};

/** How many parts go when a body component does. */
export const partsOf = (stage: Stage, index: number): number => stage.parts.filter((p) => hostOf(stage, p) === index).length;

export function duplicate(spec: VehicleSpec, path: string): Edit | null {
  const { kind, stage, index } = placeOf(path);
  const component = componentAt(spec, path);
  if (kind === "stage") return addStage(spec, spec.stages[index]!);
  if (!component) return null;
  if (kind === "body") return addBody(spec, stage, index + 1, component as BodyComponent);
  // The vehicle flies with one gimbal only.
  if (kind === "motor") return addMotor(spec, stage, { ...(component as MotorMount), gimbal: null });
  const part = component as Part;
  const host = spec.stages[stage]!.body[hostOf(spec.stages[stage]!, part)];
  return addPart(spec, stage, host ? beside(part, host.length) : part);
}

/** Next to the original rather than on top of it: behind it if there is room, else in front. */
function beside(part: Part, room: number): Part {
  const [aft] = spanInside(part, room);
  const length = axialLength(part);
  const { offset } = part.placement;
  return { ...part, placement: { ...part.placement, offset: Number((aft >= length ? offset - length : offset + length).toFixed(6)) } };
}

// --- naming and moving ----------------------------------------------------------------------------

/** Why a name cannot be used, or null when it can. */
export function whyNotNamed(spec: VehicleSpec, path: string, name: string): string | null {
  const { kind, stage, index } = placeOf(path);
  if (!name.trim()) return "A name is needed";
  if (kind === "stage") return spec.stages.some((s, i) => i !== index && s.name === name) ? "Another stage has this name" : null;
  const { body, parts, motors } = spec.stages[stage]!;
  const own = componentAt(spec, path);
  return [...body, ...parts, ...motors].some((c) => c !== own && c.name === name) ? "Something else in this stage has this name" : null;
}

/** Renames something and whatever refers to it. */
export function rename(spec: VehicleSpec, path: string, name: string): VehicleSpec {
  const { kind, stage } = placeOf(path);
  const old = kind === "stage" ? spec.stages[stage]!.name : componentAt(spec, path)!.name;
  const renamed = setIn(spec, [...path.split("."), "name"], name);
  if (kind === "body") return withStage(renamed, stage, { parts: renamed.stages[stage]!.parts.map((p) => (p.parent === old ? { ...p, parent: name } : p)) });
  return kind === "motor" ? mountCalled(renamed, old, name) : renamed;
}

const forgetMount = (spec: VehicleSpec, name: string): VehicleSpec => mountCalled(spec, name, null);

/** Events can wait for the burnout of a mount, which they name. */
function mountCalled(spec: VehicleSpec, old: string, name: string | null): VehicleSpec {
  if (spec.stages.some((s) => s.motors.some((m) => m.name === old))) return spec; // another stage has one of that name
  const follow = <T extends { after: string | null }>(event: T): T => (event.after === old ? { ...event, after: name } : event);
  return {
    ...spec,
    stages: spec.stages.map((stage) => ({
      ...stage,
      parts: stage.parts.map((p) => ("trigger" in p ? { ...p, trigger: follow(p.trigger) } : p)),
      motors: stage.motors.map((m) => ({ ...m, ignition: follow(m.ignition) })),
      separation: follow(stage.separation),
    })),
  };
}

/** Moves a body component to another position in the stack. */
export function reorder(spec: VehicleSpec, path: string, to: number): Edit {
  const { stage, index } = placeOf(path);
  const old = spec.stages[stage]!;
  if (to < 0 || to >= old.body.length) return { spec, path };
  return { spec: withStage(spec, stage, { body: moveItem(old.body, index, to), parts: pinned(old) }), path: `stages.${stage}.body.${to}` };
}

/** Whether a part can belong to what is at `onto`: a body component or a CAD model, of any stage. */
export function canAttach(spec: VehicleSpec, path: string, onto: string): boolean {
  const target = placeOf(onto);
  const { kind, stage, index } = placeOf(path);
  if (kind !== "part" || !["body", "cad"].includes(target.kind)) return false;
  const old = spec.stages[stage]!;
  return target.stage !== stage || (target.kind === "body" ? hostOf(old, old.parts[index]!) !== target.index : old.parts[index]!.parent !== null);
}

/** Gives a part another parent. It keeps its place relative to the parent unless it would hang out there. */
export function attach(spec: VehicleSpec, path: string, onto: string): Edit {
  const { stage, index } = placeOf(path);
  const target = placeOf(onto);
  const part = spec.stages[stage]!.parts[index]!;
  const host = target.kind === "body" ? spec.stages[target.stage]!.body[target.index]! : null;
  let moved: Part = { ...part, parent: host?.name ?? null };
  if (host) {
    const [aft, fore] = spanInside(moved, host.length);
    if (aft < -1e-6 || fore > host.length + 1e-6) {
      const others = spec.stages[target.stage]!.parts.filter((p) => p !== part && hostOf(spec.stages[target.stage]!, p) === target.index);
      moved = { ...moved, placement: placeInside(axialLength(part), host.length, others.map((p) => spanInside(p, host.length)), part.placement.anchor === "aft" ? "aft" : "fore") };
    }
  }
  if (target.stage === stage) return { spec: setIn(spec, path.split("."), moved), path };
  return addPart(withStage(spec, stage, { parts: removeAt(spec.stages[stage]!.parts, index) }), target.stage, moved);
}
