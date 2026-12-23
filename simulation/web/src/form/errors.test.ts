import { readFileSync } from "node:fs";
import { expect, test } from "vitest";
import type { Schemas } from "../api/types";
import { ErrorMap } from "./errors";
import { modelShape, shapeOf } from "./schema";

const schemas = JSON.parse(readFileSync(new URL("../../mock/fixtures/schemas.json", import.meta.url), "utf8")) as Schemas;
const vehicle = {
  name: "A", stages: [{ name: "s", body: [{ type: "nose_cone", length: null }, { type: "body_tube", length: 1 }], motors: [{ motor: { kind: "file", path: "" }, positions: [[0, 0]] }] }],
};
const at = (path: string, message = "bad") => ({ path, message });

test("errors land on their fields, through unions, lists and tuples", () => {
  const errors = new ErrorMap(
    [at("stages.0.body.0.length", "required"), at("stages.0.motors.0.motor.path"), at("stages.0.motors.0.positions.0.1")],
    "", shapeOf(schemas.vehicle), vehicle,
  );
  expect(errors.at("stages.0.body.0.length")).toEqual(["required"]);
  expect(errors.at("stages.0.motors.0.motor.path")).toEqual(["bad"]);
  expect(errors.at("stages.0.motors.0.positions.0.1")).toEqual(["bad"]);
  expect(errors.under("stages.0")).toBe(3);
  expect(errors.under("stages.0.body")).toBe(1);
  expect(errors.under("stage")).toBe(0);
});

test("an error without a field goes to the closest one and says where it is", () => {
  const errors = new ErrorMap([at("stages.0.body.7.length"), at("nowhere.x"), at("")], "", shapeOf(schemas.vehicle), vehicle);
  expect(errors.at("stages.0.body")).toEqual(["7.length: bad"]);
  expect(errors.at("")).toEqual(["nowhere.x: bad", "bad"]);
});

test("a form for one part of a document takes only its errors", () => {
  const errors = new ErrorMap([at("stages.0.body.1.length"), at("stages.0.body.10.length"), at("name")], "stages.0.body.1", modelShape(schemas.vehicle, "BodyTube"), vehicle.stages[0]!.body[1]);
  expect(errors.at("length")).toEqual(["bad"]);
  expect(errors.under("")).toBe(0);
  expect(errors.at("")).toEqual([]);
});

test("omitted fields report at the top of the form", () => {
  const errors = new ErrorMap([at("vehicle", "missing")], "", shapeOf(schemas.mission), { vehicle: null }, ["vehicle"]);
  expect(errors.at("")).toEqual(["vehicle: missing"]);
});
