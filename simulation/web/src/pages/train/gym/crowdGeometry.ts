import { BufferGeometry, Color, Float32BufferAttribute } from "three";
import type { VehicleMesh } from "../../../state/vehicle";

/** How finely a rocket is drawn: corners around the body, and steps along its length. */
export interface Fineness {
  around: number;
  along: number;
}

/**
 * The outside of a vehicle with a few hundred triangles, for a picture with hundreds of rockets. Vertices that lie in
 * the same cell around the axis are drawn together into one, which works for anything from a cone to a CAD model.
 * Colours are those of the components.
 */
export function simplified(mesh: VehicleMesh, { around, along }: Fineness): BufferGeometry {
  const shell = mesh.components.filter((c) => !c.internal && c.opacity > 0.5);
  const parts = shell.length > 0 ? shell : mesh.components;
  let [low, high, reach] = [Infinity, -Infinity, 0];
  for (const { vertices: v } of parts) {
    for (let i = 0; i < v.length; i += 3) {
      low = Math.min(low, v[i + 2]!);
      high = Math.max(high, v[i + 2]!);
      reach = Math.max(reach, Math.hypot(v[i]!, v[i + 1]!));
    }
  }
  const step = (high - low) / along || 1;
  const [position, color, index]: [number[], number[], number[]] = [[], [], []];
  for (const { vertices, faces, color: paint } of parts) {
    const cells = new Map<string, number>();
    const sums: number[][] = [];
    const cellOf = Uint32Array.from({ length: vertices.length / 3 }, (_, i) => {
      const [x, y, z] = [vertices[3 * i]!, vertices[3 * i + 1]!, vertices[3 * i + 2]!];
      const radius = Math.hypot(x, y);
      const sector = radius > 0.02 * reach ? Math.round((Math.atan2(y, x) / (2 * Math.PI)) * around + around) % around : -1;
      const key = `${Math.round((z - low) / step)} ${sector} ${Math.round((6 * radius) / reach)}`;
      let cell = cells.get(key);
      if (cell === undefined) {
        cells.set(key, (cell = sums.length));
        sums.push([0, 0, 0, 0]);
      }
      const sum = sums[cell]!;
      sum[0]! += x;
      sum[1]! += y;
      sum[2]! += z;
      sum[3]! += 1;
      return cell;
    });
    const first = position.length / 3;
    const rgb = new Color(paint).toArray();
    for (const [x, y, z, n] of sums as [number, number, number, number][]) {
      position.push(x / n, y / n, z / n);
      color.push(...rgb);
    }
    // Both sides of a thin wall end up in the same place. One of them is enough, the one that faces outwards.
    const seen = new Set<string>();
    for (let f = 0; f < faces.length; f += 3) {
      const corners = [cellOf[faces[f]!]!, cellOf[faces[f + 1]!]!, cellOf[faces[f + 2]!]!] as [number, number, number];
      const key = corners.toSorted((i, j) => i - j).join();
      if (new Set(corners).size < 3 || seen.has(key)) continue;
      seen.add(key);
      const [a, b, c] = corners.map((i) => first + i) as [number, number, number];
      index.push(...(facesInwards(position, a, b, c) ? [a, c, b] : [a, b, c]));
    }
  }
  const geometry = new BufferGeometry().setAttribute("position", new Float32BufferAttribute(position, 3)).setAttribute("color", new Float32BufferAttribute(color, 3)).setIndex(index);
  geometry.computeVertexNormals();
  return geometry;
}

/** Whether the front of a triangle looks towards the axis. */
function facesInwards(p: readonly number[], a: number, b: number, c: number): boolean {
  const [ux, uy, uz] = [0, 1, 2].map((i) => p[3 * b + i]! - p[3 * a + i]!) as [number, number, number];
  const [vx, vy, vz] = [0, 1, 2].map((i) => p[3 * c + i]! - p[3 * a + i]!) as [number, number, number];
  const [x, y] = [0, 1].map((i) => p[3 * a + i]! + p[3 * b + i]! + p[3 * c + i]!) as [number, number];
  return (uy * vz - uz * vy) * x + (uz * vx - ux * vz) * y < 0;
}
