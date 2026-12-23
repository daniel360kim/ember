import { expect, test } from "vitest";
import { outlinesOf } from "./outline";

/** A square tube of half width 1 around (x, 0) from z0 to z1, with vertices only at its ends. */
function box(z0: number, z1: number, x = 0) {
  const corners = [[1, 1], [-1, 1], [-1, -1], [1, -1]];
  const vertices = [z0, z1].flatMap((z) => corners.flatMap(([a, b]) => [x + a!, b!, z]));
  const faces = [0, 1, 2, 3].flatMap((k) => [k, (k + 1) % 4, k + 4, (k + 1) % 4, ((k + 1) % 4) + 4, k + 4]);
  return { vertices, faces };
}

test("a tube is full width between its ends", () => {
  const { vertices, faces } = box(0, 2);
  const [outline, ...others] = outlinesOf(vertices, faces, 10);
  expect(others).toEqual([]);
  expect(outline!.z[0]).toBe(0);
  expect(outline!.z.at(-1)).toBeCloseTo(2);
  for (const v of outline!.top) expect(v).toBeCloseTo(1);
  for (const v of outline!.bottom) expect(v).toBeCloseTo(-1);
});

test("two rail buttons on one side are two pieces on that side", () => {
  const [a, b] = [box(0, 0.1, 5), box(9.9, 10, 5)];
  const outlines = outlinesOf([...a.vertices, ...b.vertices], [...a.faces, ...b.faces.map((i) => i + 8)], 50);
  expect(outlines).toHaveLength(2);
  expect(outlines[0]!.bottom[0]).toBeCloseTo(4);
  expect(outlines[1]!.z.at(-1)).toBeCloseTo(10);
});

test("a slanted edge is followed, and nothing gives nothing", () => {
  const [fin] = outlinesOf([1, 0, 0, 3, 0, 0, 1, 0, 1], [0, 1, 2], 4);
  expect(fin!.top.map((v) => Number(v.toFixed(3)))).toEqual([3, 2.5, 2, 1.5, 1]);
  expect(fin!.bottom).toEqual([1, 1, 1, 1, 1]);
  expect(outlinesOf([], [])).toEqual([]);
});
