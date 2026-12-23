import { readFileSync } from "node:fs";
import { expect, test } from "vitest";
import type { Schemas } from "../api/types";
import { complete, emptyValue, fits, modelShape, shapeOf, switchVariant, variantOf, type Field, type Shape } from "./schema";

const schemas = JSON.parse(readFileSync(new URL("../../mock/fixtures/schemas.json", import.meta.url), "utf8")) as Schemas;
const vehicle = shapeOf(schemas.vehicle);

function field(shape: Shape, name: string): Field {
  if (shape.kind !== "object") throw new Error(`${shape.kind} has no fields`);
  return shape.fields.find((f) => f.name === name)!;
}

const model = (name: string) => modelShape(schemas.vehicle, name);

/** Every shape reachable from a document, once. */
function walk(shape: Shape, visit: (s: Shape, at: string) => void, at = "", seen = new Set<Shape>()): void {
  if (seen.has(shape)) return;
  seen.add(shape);
  visit(shape, at);
  if (shape.kind === "object") shape.fields.forEach((f) => walk(f.shape, visit, `${at}.${f.name}`, seen));
  if (shape.kind === "list") walk(shape.item, visit, `${at}[]`, seen);
  if (shape.kind === "tuple") shape.items.forEach((s, i) => walk(s, visit, `${at}[${i}]`, seen));
  if (shape.kind === "map") walk(shape.value, visit, `${at}{}`, seen);
  if (shape.kind === "union") shape.variants.forEach((v) => walk(v.shape, visit, `${at}<${v.id}>`, seen));
}

test.each(Object.keys(schemas) as (keyof Schemas)[])("the %s schema is understood completely", (name) => {
  const unknown: string[] = [];
  walk(shapeOf(schemas[name]), (s, at) => s.kind === "any" && unknown.push(at));
  // Free-form importer data is the only place without a type.
  expect(unknown.filter((at) => !at.endsWith(".metadata{}"))).toEqual([]);
});

test.each(Object.keys(schemas) as (keyof Schemas)[])("defaults of the %s schema fit their fields", (name) => {
  walk(shapeOf(schemas[name]), (s, at) => {
    if (s.kind !== "object") return;
    for (const f of s.fields) if (f.fallback !== undefined) expect(fits(f.shape, f.fallback), `${at}.${f.name}`).toBe(true);
  });
});

test("numbers know their range and unit", () => {
  const span = field(model("FinSet"), "span").shape;
  expect(span).toMatchObject({ kind: "number", nullable: false, meta: { unit: "m", display_unit: "mm", display_scale: 1000 }, range: { min: 0, minExclusive: true, integer: false } });
  expect(field(model("FinSet"), "count").shape).toMatchObject({ range: { min: 1, max: 12, integer: true } });
});

test("nullable numbers keep the unit of the field", () => {
  expect(field(model("NoseCone"), "wall_thickness").shape).toMatchObject({ kind: "number", nullable: true, meta: { unit: "m" } });
});

test("units of a list reach its numbers", () => {
  const positions = field(model("MotorMount"), "positions").shape;
  expect(positions).toMatchObject({ kind: "list", min: 1, item: { kind: "tuple" } });
  expect((positions as { item: { items: Shape[] } }).item.items[1]).toMatchObject({ kind: "number", meta: { display_unit: "mm" } });
});

test("a name or one of several models becomes one union", () => {
  const motor = field(model("MotorMount"), "motor").shape;
  if (motor.kind !== "union") throw new Error();
  expect(motor.variants.map((v) => v.id)).toEqual(["text", "curve", "grain", "file"]);
  expect(variantOf(motor, "Estes F15")!.id).toBe("text");
  expect(variantOf(motor, { kind: "file", path: "x.eng" })!.id).toBe("file");
  expect(variantOf(motor, null)).toBeUndefined();
});

test("a number or a list of numbers is a union by type", () => {
  const low = field(modelShape(schemas.mission, "Dispersion"), "low").shape;
  if (low.kind !== "union") throw new Error();
  expect(variantOf(low, 1)!.id).toBe("number");
  expect(variantOf(low, [1, 2])!.id).toBe("list");
});

test("new values take defaults, and leave required numbers empty", () => {
  expect(emptyValue(model("BodyTube"))).toMatchObject({ type: "body_tube", length: null, wall_thickness: 0.001, material: "cardboard", mass_override: null });
  expect(emptyValue(model("Stage"))).toMatchObject({ body: [], cad: null, separation: { event: "burnout", delay: 0.5 } });
});

test("switching the type keeps shared fields that still fit", () => {
  const parts = field(model("Stage"), "parts").shape;
  if (parts.kind !== "list" || parts.item.kind !== "union") throw new Error();
  const variant = (id: string) => (parts.item as Shape & { kind: "union" }).variants.find((v) => v.id === id)!;
  const chute = { type: "parachute", name: "Main", mass: 0.05, diameter: 0.6, cd: 0.8, parent: "Body", trigger: { event: "time", time: 3 } };
  expect(switchVariant(variant("streamer"), chute)).toMatchObject({ type: "streamer", name: "Main", mass: 0.05, parent: "Body", trigger: { event: "time" }, width: 0.05 });
  expect(switchVariant(variant("streamer"), { ...chute, cd: "x" })).toMatchObject({ cd: null });
  expect(switchVariant(variant("bulkhead"), "just text")).toMatchObject({ type: "bulkhead", thickness: null });
});

test("complete fills gaps at every depth and leaves the rest alone", () => {
  const done = complete(vehicle, { name: "A", stages: [{ body: [{ type: "body_tube", length: 1, diameter: 0.1 }], extra: 1 }] }) as {
    avionics: { imu: { bits: number } };
    stages: { name: string; extra: number; body: { wall_thickness: number; length: number }[] }[];
  };
  expect(done.avionics.imu.bits).toBe(16);
  expect(done.stages[0]).toMatchObject({ name: "sustainer", extra: 1 });
  expect(done.stages[0]!.body[0]).toMatchObject({ length: 1, wall_thickness: 0.001 });
  expect(fits(vehicle, done)).toBe(true);
});
