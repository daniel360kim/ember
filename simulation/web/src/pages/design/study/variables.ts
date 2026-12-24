import type { DesignVariable, FinSet, VehicleSpec } from "../../../api/specs";
import type { JsonSchema, Part } from "../../../api/types";
import { modelShape } from "../../../form";
import { getIn, setIn } from "../../../lib/path";
import { clean, displayUnit, type UnitMeta } from "../../../lib/units";
import type { Range } from "../../../ui/number";
import { hostOf } from "../edits";
import { KINDS, typeOf, type ComponentType } from "../kinds";
import { componentAt, follow, placeOf, type Component } from "../places";
import { axialLength, spanInside } from "../sizes";
import type { Objective } from "./metrics";

/** Which dimensions of a rocket a study can vary, and how far. */

/** A number of a component that a study can vary. */
export interface Dimension {
  /** Path of the component: "stages.0.parts.0". */
  component: string;
  /** In the component: "span", "placement.offset". */
  field: string;
  /** "span", "position" */
  label: string;
  value: number;
  meta: UnitMeta;
  range: Range;
}

/** With the bounds between which it may change, SI. */
export interface Chosen {
  dimension: Dimension;
  low: number;
  high: number;
}

/** The same in a form that can be kept: the component is found again by its name after the vehicle has changed. */
export interface Choice {
  component: string;
  name: string;
  type: ComponentType;
  field: string;
  low: number;
  high: number;
}

export const pathOf = ({ component, field }: Pick<Dimension, "component" | "field">): string => `${component}.${field}`;

/**
 * What is offered, by type of component. Diameters of the body are missing, because the neighbours of a tube would have to
 * follow. So is everything about small parts, which neither fly nor weigh anything worth a search.
 */
const OFFERED: Partial<Record<ComponentType, readonly string[]>> = {
  nose_cone: ["length", "wall_thickness"],
  body_tube: ["length", "wall_thickness"],
  transition: ["length", "wall_thickness"],
  mass: ["mass", "placement.offset"],
  parachute: ["diameter", "placement.offset"],
  streamer: ["length", "width"],
};
const FINS: Record<FinSet["shape"], readonly string[]> = {
  trapezoidal: ["span", "root_chord", "tip_chord", "sweep", "thickness", "count", "placement.offset"],
  elliptical: ["span", "root_chord", "thickness", "count", "placement.offset"],
  freeform: ["thickness", "count", "placement.offset"],
};

const fieldsOf = (component: Component): readonly string[] => ("type" in component && component.type === "fin_set" ? FINS[component.shape] : (OFFERED[typeOf(component)] ?? []));

const LABELS: Record<string, string> = { "placement.offset": "position", count: "number" };

/** Unit and range of a field, which may lie in a model inside the component. */
function shapeAt(schema: JsonSchema, model: string, field: string): Pick<Dimension, "meta" | "range"> | null {
  let shape = modelShape(schema, model);
  for (const key of field.split(".")) {
    const next = shape.kind === "object" ? shape.fields.find((f) => f.name === key) : undefined;
    if (!next) return null;
    shape = next.shape;
  }
  return shape.kind === "number" ? { meta: shape.meta, range: shape.range } : null;
}

/** Null if the component has no such number. */
export function dimensionAt(spec: VehicleSpec, schema: JsonSchema, path: string, field: string): Dimension | null {
  const component = componentAt(spec, path);
  const value = component && getIn(component, field.split("."));
  const shape = component && shapeAt(schema, KINDS[typeOf(component)].model, field);
  return typeof value === "number" && shape ? { component: path, field, label: LABELS[field] ?? field.split(".").at(-1)!.replaceAll("_", " "), value, ...shape } : null;
}

/** Everything about a component that a study can vary, in the order in which people think of it. */
export function dimensionsOf(spec: VehicleSpec, schema: JsonSchema, path: string): Dimension[] {
  const component = componentAt(spec, path);
  return component ? fieldsOf(component).flatMap((field) => dimensionAt(spec, schema, path, field) ?? []) : [];
}

// --- keeping a choice ------------------------------------------------------------------------------------

export function toKeep(spec: VehicleSpec, { dimension: { component, field }, low, high }: Chosen): Choice {
  const { name, type } = { name: componentAt(spec, component)!.name, type: typeOf(componentAt(spec, component)!) };
  return { component, name, type, field, low, high };
}

/** What was chosen, as far as the vehicle still has it. */
export function foundAgain(spec: VehicleSpec, schema: JsonSchema, choices: readonly Choice[]): Chosen[] {
  return choices.flatMap(({ component, name, type, field, low, high }) => {
    const path = follow(spec, component, name);
    const now = componentAt(spec, path);
    const dimension = now && typeOf(now) === type ? dimensionAt(spec, schema, path, field) : null;
    return dimension ? [{ dimension, low, high }] : [];
  });
}

/** Position of a component in the tree, to sort by. */
function rank(path: string): number {
  const { kind, stage, index } = placeOf(path);
  return 1e6 * stage + 1e3 * ["body", "part", "motor"].indexOf(kind) + index;
}

export interface Group {
  component: string;
  dimensions: Dimension[];
}

/** The components of what was chosen and the selected one, with all of their dimensions, in the order of the tree. */
export function groupsOf(spec: VehicleSpec, schema: JsonSchema, chosen: readonly Chosen[], selected: string): Group[] {
  const paths = new Set([...chosen.map((c) => c.dimension.component), selected]);
  return [...paths]
    .map((component): Group => {
      const offered = dimensionsOf(spec, schema, component);
      const others = chosen.map((c) => c.dimension).filter((d) => d.component === component && !offered.some((o) => o.field === d.field));
      return { component, dimensions: [...offered, ...others] };
    })
    .filter((group) => group.dimensions.length > 0)
    .sort((a, b) => rank(a.component) - rank(b.component));
}

// --- bounds -------------------------------------------------------------------------------------------------

/** How far a dimension may move at first, as fractions of what it is now. */
const LESS = 0.6;
const MORE = 1.5;
/** A part may slide by this share of the free room in its parent. */
const SLIDE = 0.25;

/** Two digits in the unit that people read. */
function rounded(value: number, meta: UnitMeta): number {
  const { scale } = displayUnit(meta);
  return clean(Number((value * scale).toPrecision(2)) / scale);
}

/** Bounds to start with: wide enough to find something, narrow enough that it is still the same rocket. */
export function proposedBounds(spec: VehicleSpec, { component: path, field, value, meta, range }: Dimension): [low: number, high: number] {
  if (range.integer) return [Math.min(3, value), Math.max(6, value + 1)];
  if (field === "placement.offset") return slide(spec, path, value);
  if (value === 0) {
    // Nothing to go by but the part itself: an edge that does not lean back can do so by as much as the fin is deep.
    const part = componentAt(spec, path);
    return [0, rounded(part && "root_chord" in part ? part.root_chord : 0.05, meta)];
  }
  const [low, high] = value > 0 ? [LESS * value, MORE * value] : [MORE * value, LESS * value];
  const least = field === "length" && placeOf(path).kind === "body" ? Math.min(value, roomNeeded(spec, path)) : (range.min ?? -Infinity);
  return [Math.max(rounded(low, meta), least), Math.min(rounded(high, meta), range.max ?? Infinity)];
}

const OUTSIDE: readonly Part["type"][] = ["fin_set", "launch_lug", "rail_buttons", "protuberance"];

/** How long a tube has to be for what is in it: parts at either end keep their distance from it, and must not run into each other. */
function roomNeeded(spec: VehicleSpec, path: string): number {
  const { stage: s, index } = placeOf(path);
  const stage = spec.stages[s]!;
  const room = stage.body[index]!.length;
  const parts = stage.parts.filter((part) => hostOf(stage, part) === index);
  const from = (anchor: "fore" | "aft") =>
    parts.filter((part) => part.placement.anchor === anchor && !OUTSIDE.includes(part.type)).map((part) => (anchor === "fore" ? room - spanInside(part, room)[0] : spanInside(part, room)[1]));
  const needed = Math.max(...parts.map(axialLength), Math.max(0, ...from("fore")) + Math.max(0, ...from("aft")));
  return Math.ceil(1e3 * clean(needed)) / 1e3;
}

/** A part stays inside its parent wherever it slides. */
function slide(spec: VehicleSpec, path: string, value: number): [number, number] {
  const stage = spec.stages[placeOf(path).stage]!;
  const part = componentAt(spec, path) as Part;
  const room = stage.body[hostOf(stage, part)]?.length ?? 0;
  const [aft, fore] = spanInside(part, room);
  const step = SLIDE * Math.max(0, room - axialLength(part));
  const [down, up] = [Math.min(step, Math.max(0, aft)), Math.min(step, Math.max(0, room - fore))];
  const least = 0.002; // one that is wedged in needs bounds, too
  const tidy = (metres: number) => Math.round(1e4 * metres) / 1e4;
  return [tidy(value - down), tidy(value + Math.max(up, down > least ? 0 : least))];
}

/** Why a study cannot search between these bounds. */
export function boundsProblem({ dimension: { range }, low, high }: Chosen): string | null {
  if (!(low < high)) return "The lower bound has to be below the upper one";
  const below = range.min !== undefined && (range.minExclusive ? low <= range.min : low < range.min);
  return below || (range.max !== undefined && high > range.max) ? "The bounds go beyond what is possible" : null;
}

/** Whether a builder can put a part elsewhere without changing anything else. */
const isMovable = (c: Component): boolean => "kind" in c && ["battery", "payload", "ballast"].includes(c.kind);

/**
 * What is worth trying first: the parachute for where it lands, otherwise the shape of the fins, or the lengths of a rocket that has
 * none. How well that one can be steered also depends on where its weight sits.
 */
export function proposedChoice(spec: VehicleSpec, schema: JsonSchema, objective: Objective): Chosen[] {
  const first = (list: "body" | "parts", wanted: ComponentType | ((c: Component) => boolean), fields: readonly string[]): Chosen[] => {
    const is = (c: Component) => (typeof wanted === "string" ? typeOf(c) === wanted : wanted(c));
    const stage = spec.stages.findIndex((s) => s[list].some(is));
    if (stage < 0) return [];
    const path = `stages.${stage}.${list}.${spec.stages[stage]![list].findIndex(is)}`;
    return dimensionsOf(spec, schema, path)
      .filter((d) => fields.includes(d.field))
      .map((dimension) => {
        const [low, high] = proposedBounds(spec, dimension);
        return { dimension, low, high };
      });
  };
  const parachute = objective === "minimize_drift" ? first("parts", "parachute", ["diameter"]) : [];
  if (parachute.length > 0) return parachute;
  const fins = first("parts", "fin_set", ["span", "root_chord", "sweep"]);
  const lengths = () => [...first("body", "nose_cone", ["length"]), ...first("body", "body_tube", ["length"])];
  return fins.length > 0 ? fins : [...lengths(), ...(objective === "maximize_wind" ? first("parts", isMovable, ["placement.offset"]) : [])];
}

// --- other values ----------------------------------------------------------------------------------------------

/** The vehicle with these values of the variables. */
export const withValues = (spec: VehicleSpec, variables: readonly Pick<DesignVariable, "path">[], values: readonly number[]): VehicleSpec =>
  variables.reduce((next, { path }, i) => setIn(next, path.split("."), values[i]!), spec);
