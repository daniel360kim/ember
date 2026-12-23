import { expect, test } from "vitest";
import type { FlowSlice } from "./flow";
import { shownSlices } from "./slices";

const field = { data: new Float32Array(4), size: 1 };
const along: FlowSlice = { name: "symmetry plane", origin: [0, 0, 0], du: [0, 0, 0.1], dv: [0.1, 0, 0], columns: 2, rows: 2, fields: { mach: field, cp: field } };
const across = (z: number): FlowSlice => ({ ...along, name: `at ${z}`, origin: [0, 0, z], du: [0.1, 0, 0], dv: [0, 0.1, 0] });
const FRESH = { quantity: null, planes: {}, position: {} };

test("the slice along the body comes first, cuts across it on request", () => {
  const solution = [across(0), across(0.5), across(1), along];
  const { sets, slices, quantity } = shownSlices(solution, FRESH);
  expect(slices).toEqual([along]);
  expect(quantity).toBe("cp");
  expect(sets.map((s) => s.on)).toEqual([true, false]);
  const cut = sets[1]!.id;
  expect(shownSlices(solution, { ...FRESH, planes: { [cut]: true }, position: { [cut]: 1 } }).slices.map((s) => s.name)).toEqual(["symmetry plane", "at 1"]);
});

test("a solution with cuts only shows one of them", () => {
  expect(shownSlices([across(0), across(1)], FRESH).slices.map((s) => s.name)).toEqual(["at 0"]);
});

test("a quantity this solution does not have gives way to one it has", () => {
  expect(shownSlices([along], { ...FRESH, quantity: "mach" }).quantity).toBe("mach");
  expect(shownSlices([along], { ...FRESH, quantity: "vorticity" }).quantity).toBe("cp");
  expect(shownSlices([], FRESH)).toEqual({ quantities: [], quantity: null, sets: [], slices: [] });
});
