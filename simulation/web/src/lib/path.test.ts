import { expect, test } from "vitest";
import { getIn, moveItem, pathKey, placeName, removeAt, setIn } from "./path";

const doc = { name: "a", stages: [{ body: [{ length: 1 }, { length: 2 }], parts: [] as unknown[] }] };

test("setIn copies along the path only", () => {
  const next = setIn(doc, ["stages", 0, "body", 1, "length"], 5);
  expect(getIn(next, ["stages", 0, "body", 1, "length"])).toBe(5);
  expect(doc.stages[0]!.body[1]!.length).toBe(2);
  expect(next.stages[0]!.body[0]).toBe(doc.stages[0]!.body[0]);
  expect(next.stages[0]!.parts).toBe(doc.stages[0]!.parts);
  expect(Array.isArray(next.stages)).toBe(true);
});

test("setIn creates missing objects and replaces the root at an empty path", () => {
  expect(setIn({}, ["a", "b"], 1)).toEqual({ a: { b: 1 } });
  expect(setIn({ a: null }, ["a", "b"], 1)).toEqual({ a: { b: 1 } });
  expect(setIn(doc, [], 3)).toBe(3);
});

test("list helpers and keys", () => {
  expect(moveItem(["a", "b", "c"], 0, 2)).toEqual(["b", "c", "a"]);
  expect(moveItem(["a", "b", "c"], 2, 0)).toEqual(["c", "a", "b"]);
  expect(removeAt([1, 2, 3], 1)).toEqual([1, 3]);
  expect(pathKey(["stages", 0, "name"])).toBe("stages.0.name");
  expect(getIn(doc, ["stages", 3, "x"])).toBeUndefined();
});

test("places are called by the named thing they belong to", () => {
  const vehicle = { name: "Atlas", stages: [{ name: "sustainer", body: [{ name: "Airframe", placement: {} }], motors: [{ name: "", positions: [[0, 0]] }] }] };
  expect(placeName(vehicle, "stages.0.body.0.wall_thickness")).toBe("Airframe: wall thickness");
  expect(placeName(vehicle, "stages.0.body.0.placement.offset")).toBe("Airframe: placement offset");
  expect(placeName(vehicle, "stages.0")).toBe("sustainer");
  expect(placeName(vehicle, "stages.0.motors.0.positions.0")).toBe("sustainer: motors 1 positions 1");
  expect(placeName(vehicle, "description")).toBe("description");
  expect(placeName(vehicle, "")).toBe("");
});
