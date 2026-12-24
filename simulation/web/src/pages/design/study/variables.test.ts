import { expect, test } from "vitest";
import schemas from "../../../../mock/fixtures/schemas.json";
import { completeVehicle } from "../../../../mock/vehicles";
import type { JsonSchema } from "../../../api/types";
import { setIn } from "../../../lib/path";
import { remove } from "../edits";
import { boundsProblem, dimensionAt, dimensionsOf, foundAgain, groupsOf, pathOf, proposedBounds, proposedChoice, toKeep, withValues, type Chosen } from "./variables";

const schema = (schemas as unknown as Record<string, JsonSchema>).vehicle!;
const spec = completeVehicle({
  name: "Dart",
  stages: [
    {
      name: "sustainer",
      body: [{ type: "nose_cone", name: "nose", length: 0.1, diameter: 0.04 }, { type: "body_tube", name: "tube", length: 0.4, diameter: 0.04 }],
      parts: [
        { type: "mass", name: "altimeter", mass: 0.012, length: 0.05, parent: "tube", placement: { anchor: "fore", offset: -0.02 } },
        { type: "fin_set", name: "fins", parent: "tube", span: 0.06, root_chord: 0.09, tip_chord: 0, sweep: 0, count: 3 },
        { type: "parachute", name: "chute", parent: "tube", diameter: 0.5 },
        { type: "launch_lug", name: "lug", parent: "tube" },
      ],
      motors: [{ name: "main", motor: "Estes F15" }],
    },
  ],
});
const FINS = "stages.0.parts.1";
const at = (field: string, path = FINS) => dimensionAt(spec, schema, path, field)!;
const chosen = (field: string, path = FINS): Chosen => ({ dimension: at(field, path), low: 0, high: 1 });

test("what can be varied depends on the component", () => {
  const fields = (path: string) => dimensionsOf(spec, schema, path).map((d) => d.label);
  expect(fields(FINS)).toEqual(["span", "root chord", "tip chord", "sweep", "thickness", "number", "position"]);
  expect(fields("stages.0.body.1")).toEqual(["length", "wall thickness"]);
  for (const nothing of ["", "stages.0", "stages.0.parts.3", "stages.0.motors.0"]) expect(fields(nothing)).toEqual([]);
  expect(at("span")).toMatchObject({ value: 0.06, meta: { display_unit: "mm" } });
  expect(dimensionsOf(setIn(spec, [...FINS.split("."), "shape"], "elliptical"), schema, FINS).map((d) => d.field)).not.toContain("sweep");
});

test("bounds to start with keep the rocket recognisable and possible", () => {
  const bounds = (field: string, path = FINS) => proposedBounds(spec, at(field, path));
  expect(bounds("span")).toEqual([0.036, 0.09]);
  expect(bounds("count")).toEqual([3, 6]);
  // Nothing to go by: an edge that does not lean back yet.
  expect(bounds("sweep")).toEqual([0, 0.09]);
  // A part stays in its tube: 20 mm to the front end, and a quarter of the free 350 mm to the other side.
  expect(bounds("placement.offset", "stages.0.parts.0")).toEqual([-0.1075, 0]);
  // A tube of 400 mm may lose 40 percent, but not if the parachute and a battery at the other end would run into each other.
  expect(bounds("length", "stages.0.body.1")).toEqual([0.24, 0.6]);
  const full = setIn(spec, ["stages", 0, "parts", 2, "placement"], { anchor: "aft", offset: 0.2 });
  expect(proposedBounds(full, dimensionAt(full, schema, "stages.0.body.1", "length")!)).toEqual([0.35, 0.6]);
  for (const path of ["stages.0.body.0", "stages.0.body.1", FINS, "stages.0.parts.0", "stages.0.parts.2"]) {
    for (const dimension of dimensionsOf(spec, schema, path)) {
      const [low, high] = proposedBounds(spec, dimension);
      expect(boundsProblem({ dimension, low, high }), pathOf(dimension)).toBeNull();
      expect(low <= dimension.value && dimension.value <= high, pathOf(dimension)).toBe(true);
    }
  }
});

test("bounds that leave nothing to search or go too far are told", () => {
  expect(boundsProblem({ ...chosen("span"), low: 0.05, high: 0.05 })).toContain("below the upper");
  expect(boundsProblem({ ...chosen("span"), low: 0, high: 0.05 })).toContain("possible");
  expect(boundsProblem({ ...chosen("tip_chord"), low: 0, high: 0.05 })).toBeNull();
  expect(boundsProblem({ ...chosen("count"), low: 3, high: 20 })).toContain("possible");
});

test("a choice follows its component, and goes with it", () => {
  const kept = [chosen("span"), chosen("placement.offset", "stages.0.parts.0")].map((c) => toKeep(spec, c));
  const paths = (s: typeof spec) => foundAgain(s, schema, kept).map((c) => pathOf(c.dimension));
  expect(paths(spec)).toEqual([`${FINS}.span`, "stages.0.parts.0.placement.offset"]);
  const [altimeter, ...others] = spec.stages[0]!.parts;
  expect(paths(setIn(spec, ["stages", 0, "parts"], [...others, altimeter]))).toEqual(["stages.0.parts.0.span", "stages.0.parts.3.placement.offset"]);
  // What moves up into its place is something else.
  expect(paths(remove(spec, "stages.0.parts.0")!.spec)).toEqual(["stages.0.parts.0.span"]);
});

test("the selected component joins those with a choice, in the order of the tree", () => {
  const groups = groupsOf(spec, schema, [chosen("span"), chosen("length", "stages.0.body.1")], "stages.0.body.0");
  expect(groups.map((g) => g.component)).toEqual(["stages.0.body.0", "stages.0.body.1", FINS]);
  // Something from a file that is not offered here can still be seen and taken out.
  expect(groupsOf(spec, schema, [chosen("diameter", "stages.0.body.1")], "")[0]!.dimensions.map((d) => d.field)).toEqual(["length", "wall_thickness", "diameter"]);
  expect(groupsOf(spec, schema, [], "stages.0.parts.3")).toEqual([]);
});

test("the proposal suits the goal and the rocket", () => {
  const fields = (s: typeof spec, objective: Parameters<typeof proposedChoice>[2]) => proposedChoice(s, schema, objective).map((c) => pathOf(c.dimension));
  expect(fields(spec, "maximize_apogee")).toEqual([`${FINS}.span`, `${FINS}.root_chord`, `${FINS}.sweep`]);
  expect(fields(spec, "minimize_drift")).toEqual(["stages.0.parts.2.diameter"]);
  const bare = remove(remove(spec, "stages.0.parts.2")!.spec, FINS)!.spec;
  for (const goal of ["minimize_mass", "minimize_drift"] as const) expect(fields(bare, goal)).toEqual(["stages.0.body.0.length", "stages.0.body.1.length"]);
  const heavy = completeVehicle({ name: "x", stages: [{ name: "s", body: [{ type: "body_tube", length: 0.8, diameter: 0.08 }], parts: [{ type: "mass", kind: "structure", mass: 0.2 }, { type: "mass", kind: "battery", mass: 0.06, length: 0.06 }], motors: [] }] });
  expect(fields(heavy, "maximize_wind")).toEqual(["stages.0.body.0.length", "stages.0.parts.1.placement.offset"]);
});

test("other values make another vehicle", () => {
  const other = withValues(spec, [{ path: `${FINS}.span` }, { path: "stages.0.parts.0.placement.offset" }], [0.05, -0.1]);
  expect(other.stages[0]!.parts[1]).toMatchObject({ span: 0.05, root_chord: 0.09 });
  expect((other.stages[0]!.parts[0] as { placement: object }).placement).toMatchObject({ anchor: "fore", offset: -0.1 });
  expect(spec.stages[0]!.parts[1]).toMatchObject({ span: 0.06 });
});
