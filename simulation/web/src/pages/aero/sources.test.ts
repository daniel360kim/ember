import { expect, test } from "vitest";
import type { AeroRun, AeroSample, RunInfo } from "../../api/types";
import { databaseId, databaseLabel, effectOf, fitsShape, newestSources, nextSlots } from "./sources";

const run = (id: string, rest: Partial<AeroRun> = {}) => ({
  info: { id, name: id } as RunInfo,
  found: { id, vehicle: "Atlas", geometry: "shape", ref_diameter: 0.07, solutions: [], samples: [{} as AeroSample], database: true, ...rest } as AeroRun,
});

test("a run fits as long as the shape does; its name counts only when the shape is unknown", () => {
  expect(fitsShape(run("a"), "shape", "Sparrow")).toBe(true);
  expect(fitsShape(run("a"), "other", "Atlas")).toBe(false);
  expect(fitsShape(run("a", { geometry: null }), "shape", "Atlas")).toBe(true);
  expect(fitsShape(run("a", { geometry: null, vehicle: undefined, error: "damaged" }), "shape", "Atlas")).toBe(false);
  expect(fitsShape({ ...run("a"), found: null }, "shape", "Atlas")).toBe(true);
});

test("the newest runs of this shape are drawn, as many as there are colours", () => {
  const runs = [{ ...run("h"), found: null }, run("g"), run("f", { samples: [] }), run("e", { geometry: "x" }), run("d"), run("c"), run("b"), run("a"), run("0")];
  expect(newestSources(runs, "shape", "Atlas")).toEqual(["g", "d", "c", "b", "a"]);
});

test("runs keep their colours while others come and go", () => {
  const [a, b, c] = [run("a"), run("b"), run("c")];
  let slots = nextSlots([], false, [b, a], "shape", "Atlas");
  expect(slots).toEqual(["a", "b"]);
  slots = nextSlots(slots, false, [c, b, a], "shape", "Atlas");
  expect(slots).toEqual(["a", "b", "c"]);
  expect(nextSlots(slots, true, [c, a], "shape", "Atlas")).toEqual(["a", "", "c"]); // b was deleted
  expect(nextSlots(slots, false, [c, b, a], "other", "Sparrow")).toEqual([]);
});

test("what a database does to the flight model depends on what its solver knows", () => {
  const sample = (rest: Partial<AeroSample>) => ({ alpha: 0.05, ca: null, cn_alpha: null, viscous: true, ...rest }) as AeroSample;
  expect(effectOf([sample({ ca: 0.4 }), sample({ ca: 0.4, cn_alpha: 2 })])).toBe("Corrects all forces.");
  expect(effectOf([sample({ ca: 0.4 })])).toBe("Corrects the axial force.");
  expect(effectOf([sample({ cn_alpha: 2 })])).toBe("Corrects the normal force and where it acts.");
  // An Euler solution has an axial force, but not one the flight model takes.
  expect(effectOf([sample({ ca: 0.2, cn_alpha: 2, viscous: false })])).toMatch(/^Corrects the normal force.*lies off them/);
  // At larger angles real air leaves the body, of which such a solver knows nothing.
  expect(effectOf([sample({ alpha: 0.2, cn_alpha: 2, viscous: false }), sample({ alpha: 0, ca: 0.2, viscous: false })])).toMatch(/^Changes nothing/);
});

test("the file of a database leads back to its run", () => {
  expect(databaseId("../aero/20261223-sweep-1a2b.json")).toBe("20261223-sweep-1a2b");
  expect(databaseId("/home/me/runs/20261223-sweep-1a2b/artifacts/database.json")).toBe("20261223-sweep-1a2b");
  expect(databaseId("tunnel.JSON")).toBe("tunnel");
  expect(databaseId(null)).toBeNull();
  expect(databaseLabel("20261223-201849-wide-sweep-1a2b")).toBe("wide-sweep");
  expect(databaseLabel("tunnel-2026")).toBe("tunnel-2026");
});
