import type { JsonSchema } from "../api/types";
import { fieldLabel, humanize } from "../lib/format";
import type { UnitMeta } from "../lib/units";
import type { Range } from "../ui/number";

/**
 * JSON Schema, prepared for drawing a form: references resolved, "or null" folded into a
 * flag, units handed down to the numbers they apply to, and tagged and untagged unions
 * brought into one form.
 */
export type Shape =
  | { kind: "object"; nullable: boolean; model: string; fields: Field[] }
  | { kind: "list"; nullable: boolean; item: Shape; min: number }
  | { kind: "tuple"; nullable: boolean; items: Shape[] }
  | { kind: "map"; nullable: boolean; value: Shape }
  | { kind: "union"; nullable: boolean; variants: Variant[] }
  | { kind: "number"; nullable: boolean; range: Range; meta: UnitMeta }
  | { kind: "choice"; nullable: boolean; options: string[] }
  | { kind: "text"; nullable: boolean }
  | { kind: "boolean"; nullable: boolean }
  | { kind: "constant"; nullable: boolean; value: unknown }
  | { kind: "any"; nullable: boolean };

export interface Field {
  name: string;
  label: string;
  help: string;
  group: string;
  advanced: boolean;
  required: boolean;
  /** Undefined when the schema gives none. */
  fallback: unknown;
  shape: Shape;
}

export interface Variant {
  id: string;
  label: string;
  /** Name of the field that carries `id`, for tagged unions. */
  tag: string | null;
  shape: Shape;
}

export class SchemaError extends Error {}

/** Reads one schema document. Shapes are cached, so the same node always gives the same object. */
class Reader {
  private readonly root: JsonSchema;
  private readonly cache = new Map<string, Shape>();
  private readonly ids = new Map<JsonSchema, number>();

  constructor(root: JsonSchema) {
    this.root = root;
  }

  read(node: JsonSchema, unit: UnitMeta = {}, model = ""): Shape {
    if (node.$ref) {
      const name = node.$ref.split("/").pop()!;
      const target = name === this.root.title ? this.root : this.root.$defs?.[name];
      if (!target) throw new SchemaError(`schema refers to unknown model ${name}`);
      return this.read(target, unit, name);
    }
    if (!this.ids.has(node)) this.ids.set(node, this.ids.size);
    const key = `${this.ids.get(node)}|${unit.unit ?? ""}|${unit.display_unit ?? ""}`;
    let shape = this.cache.get(key);
    if (!shape) this.cache.set(key, (shape = this.build(node, unit, model || node.title || "")));
    return shape;
  }

  private build(node: JsonSchema, unit: UnitMeta, model: string): Shape {
    const nullable = false;
    if (node.const !== undefined) return { kind: "constant", nullable, value: node.const };
    if (node.enum) return { kind: "choice", nullable, options: node.enum.map(String) };
    if (node.anyOf ?? node.oneOf) return this.union(node, unit);
    if (node.prefixItems) return { kind: "tuple", nullable, items: node.prefixItems.map((item) => this.read(item, unit)) };
    switch (node.type) {
      case "number":
      case "integer":
        return {
          kind: "number", nullable, meta: unit,
          range: {
            min: node.minimum ?? node.exclusiveMinimum, minExclusive: node.exclusiveMinimum !== undefined,
            max: node.maximum ?? node.exclusiveMaximum, maxExclusive: node.exclusiveMaximum !== undefined,
            integer: node.type === "integer",
          },
        };
      case "string":
        return { kind: "text", nullable };
      case "boolean":
        return { kind: "boolean", nullable };
      case "array":
        return { kind: "list", nullable, item: node.items ? this.read(node.items, unit) : { kind: "any", nullable }, min: node.minItems ?? 0 };
      case "object":
        if (node.properties) return this.object(node, model);
        return { kind: "map", nullable, value: typeof node.additionalProperties === "object" ? this.read(node.additionalProperties, unit) : { kind: "any", nullable } };
      default:
        return { kind: "any", nullable };
    }
  }

  private object(node: JsonSchema, model: string): Shape {
    const read = (name: string, property: JsonSchema): Field => {
      const { unit, display_unit, display_scale } = property;
      const meta: UnitMeta = unit ? { unit, display_unit, display_scale } : {};
      return {
        name,
        label: fieldLabel(name, unit),
        help: property.description ?? "",
        group: property.group ?? "",
        advanced: property.advanced ?? false,
        required: node.required?.includes(name) ?? false,
        fallback: property.default,
        shape: this.read(property, meta),
      };
    };
    let fields: Field[] | undefined;
    return {
      kind: "object",
      nullable: false,
      model,
      // Read on demand: a vehicle schema unfolds to thousands of fields, few of which are shown.
      get fields() {
        return (fields ??= Object.entries(node.properties!).map(([name, property]) => read(name, property)));
      },
    };
  }

  private union(node: JsonSchema, unit: UnitMeta): Shape {
    const options = (node.anyOf ?? node.oneOf)!;
    const rest = options.filter((option) => option.type !== "null");
    const nullable = rest.length < options.length;
    if (rest.length === 1) return withNull(this.read(rest[0]!, unit), nullable);
    if (node.discriminator) {
      const { propertyName: tag, mapping } = node.discriminator;
      // The options keep the order of the Python code; the mapping is alphabetical.
      const ids = new Map(Object.entries(mapping).map(([id, ref]) => [ref, id]));
      return {
        kind: "union", nullable,
        variants: rest.map((option) => {
          const id = ids.get(option.$ref!)!;
          return { id, label: humanize(id), tag, shape: this.read(option, unit) };
        }),
      };
    }
    return {
      kind: "union", nullable,
      variants: rest.flatMap((option): Variant[] => {
        const shape = this.read(option, unit);
        if (shape.kind === "union") return shape.variants; // "a name, or one of these models"
        return [{ id: shape.kind, label: UNTAGGED[shape.kind] ?? humanize(shape.kind), tag: null, shape }];
      }),
    };
  }
}

const UNTAGGED: Partial<Record<Shape["kind"], string>> = { text: "By name", object: "Custom", number: "One value", list: "List" };

const nullableTwins = new WeakMap<Shape, Shape>();

function withNull(shape: Shape, nullable: boolean): Shape {
  if (!nullable || shape.nullable) return shape;
  let twin = nullableTwins.get(shape);
  if (!twin) {
    // Keeps the lazy getter of object shapes, which a spread would evaluate.
    twin = Object.create(shape, { nullable: { value: true, enumerable: true } }) as Shape;
    nullableTwins.set(shape, twin);
  }
  return twin;
}

const readers = new WeakMap<JsonSchema, Reader>();

/** The shape of a whole schema document. */
export function shapeOf(schema: JsonSchema): Shape {
  let reader = readers.get(schema);
  if (!reader) readers.set(schema, (reader = new Reader(schema)));
  return reader.read(schema);
}

/** The shape of one model inside a document, such as "FinSet" in the vehicle schema. */
export function modelShape(schema: JsonSchema, model: string): Shape {
  shapeOf(schema);
  return readers.get(schema)!.read({ $ref: `#/$defs/${model}` });
}

// --- values ------------------------------------------------------------------------------

/**
 * A new value of a shape. Required numbers without a default start out as null, which the
 * form shows as an empty field that has to be filled in.
 */
export const emptyValue = (shape: Shape): unknown => (shape.nullable ? null : newValue(shape));

/** The same for a shape that may be null, when it is not going to be. */
export function newValue(shape: Shape): unknown {
  switch (shape.kind) {
    case "object":
      return Object.fromEntries(shape.fields.map((field) => [field.name, fieldDefault(field)]));
    case "list":
      return Array.from({ length: shape.min }, () => emptyValue(shape.item));
    case "tuple":
      return shape.items.map(emptyValue);
    case "map":
      return {};
    case "union":
      return emptyValue(shape.variants[0]!.shape);
    case "number":
      return null;
    case "choice":
      return shape.options[0];
    case "text":
      return "";
    case "boolean":
      return false;
    case "constant":
      return shape.value;
    case "any":
      return null;
  }
}

export const fieldDefault = (field: Field): unknown => (field.fallback === undefined ? emptyValue(field.shape) : field.fallback);

const isObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);

/** The variant of a union that a value belongs to, judged by its tag or its JSON type. */
export function variantOf(shape: Shape & { kind: "union" }, value: unknown): Variant | undefined {
  return shape.variants.find(({ id, tag, shape: s }) => {
    if (tag) return isObject(value) && value[tag] === id;
    switch (s.kind) {
      case "text":
      case "choice":
        return typeof value === "string";
      case "number":
        return typeof value === "number";
      case "list":
      case "tuple":
        return Array.isArray(value);
      default:
        return isObject(value);
    }
  });
}

/** Whether a value could stand at a place of this shape, ignoring ranges. */
export function fits(shape: Shape, value: unknown): boolean {
  if (value === null) return shape.nullable;
  switch (shape.kind) {
    case "object":
    case "map":
      return isObject(value);
    case "list":
      return Array.isArray(value) && value.every((item) => fits(shape.item, item));
    case "tuple":
      return Array.isArray(value) && value.length === shape.items.length && value.every((item, i) => fits(shape.items[i]!, item));
    case "union":
      return variantOf(shape, value) !== undefined;
    case "number":
      return typeof value === "number";
    case "choice":
      return shape.options.includes(value as string);
    case "text":
      return typeof value === "string";
    case "boolean":
      return typeof value === "boolean";
    case "constant":
      return value === shape.value;
    case "any":
      return true;
  }
}

/** Value after choosing another variant: its defaults, with everything the two have in common kept. */
export function switchVariant(variant: Variant, old: unknown): unknown {
  const fresh = emptyValue(variant.shape);
  if (variant.shape.kind !== "object" || !isObject(old) || !isObject(fresh)) return fresh;
  const kept = variant.shape.fields.filter((f) => f.name !== variant.tag && f.name in old && fits(f.shape, old[f.name]));
  return { ...fresh, ...Object.fromEntries(kept.map((f) => [f.name, old[f.name]])) };
}

/** Fills in the default of every field a document leaves out. */
export function complete(shape: Shape, value: unknown): unknown {
  if (value === null) return null;
  if (value === undefined) return emptyValue(shape);
  if (shape.kind === "object" && isObject(value)) {
    return { ...value, ...Object.fromEntries(shape.fields.map((f) => [f.name, value[f.name] === undefined ? fieldDefault(f) : complete(f.shape, value[f.name])])) };
  }
  if (shape.kind === "list" && Array.isArray(value)) return value.map((item) => complete(shape.item, item));
  if (shape.kind === "union") {
    const variant = variantOf(shape, value);
    return variant ? complete(variant.shape, value) : value;
  }
  return value;
}
