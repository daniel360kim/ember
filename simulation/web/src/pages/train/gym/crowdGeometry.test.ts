import { CylinderGeometry, type BufferGeometry } from "three";
import { expect, test } from "vitest";
import type { VehicleMesh } from "../../../state/vehicle";
import { simplified } from "./crowdGeometry";

type Component = VehicleMesh["components"][number];

/** A tube along z as the server sends it: many corners around, none between its ends, and a wall with two sides. */
function tube(radius: number, from: number, to: number, rest: Partial<Component> = {}): Component {
  const sides = [radius, 0.96 * radius].map((r) => new CylinderGeometry(r, r, to - from, 48, 1, true).rotateX(Math.PI / 2).translate(0, 0, (from + to) / 2).toNonIndexed());
  const outer = Array.from(sides[0]!.getAttribute("position").array);
  const inner = Array.from(sides[1]!.getAttribute("position").array);
  const vertices = Float32Array.from([...outer, ...inner]);
  const count = outer.length / 9;
  const faces = Uint32Array.from([...Array(3 * count).keys(), ...Array.from({ length: count }, (_, f) => [0, 2, 1].map((k) => 3 * (count + f) + k)).flat()]);
  return { name: "tube", type: "body_tube", internal: false, color: "#ff0000", opacity: 1, vertices, faces, ...rest };
}

const triangles = (geometry: BufferGeometry) => geometry.getIndex()!.count / 3;

test("keeps the size with a fraction of the triangles, and turns the outside out", () => {
  const geometry = simplified({ components: [tube(0.04, 0, 0.8)] }, { around: 12, along: 20 });
  expect(triangles(geometry)).toBe(24);
  geometry.computeBoundingBox();
  const { min, max } = geometry.boundingBox!;
  expect(min.z).toBeCloseTo(0, 5);
  expect(max.z).toBeCloseTo(0.8, 5);
  expect(max.x).toBeGreaterThan(0.037);
  expect(max.x).toBeLessThanOrEqual(0.0401);
  const [position, normal] = [geometry.getAttribute("position"), geometry.getAttribute("normal")];
  for (let i = 0; i < position.count; i++) expect(position.getX(i) * normal.getX(i) + position.getY(i) * normal.getY(i)).toBeGreaterThan(0.03);
});

test("leaves out what cannot be seen from outside", () => {
  const inside = tube(0.02, 0.1, 0.2, { internal: true });
  const both = simplified({ components: [tube(0.04, 0, 0.8), inside] }, { around: 12, along: 20 });
  expect(triangles(both)).toBe(24);
  expect(triangles(simplified({ components: [inside] }, { around: 12, along: 20 }))).toBe(24); // unless there is nothing else
});
