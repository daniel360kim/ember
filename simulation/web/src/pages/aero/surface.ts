import type { FlowSurface } from "./flow";

/** Triangles with their own corners, for a mesh without shared vertices. */
export interface Corners {
  positions: Float32Array;
  normals: Float32Array;
  /** Pressure coefficient, NaN where it is not known. */
  values: Float32Array;
  /** Of each triangle, m^2. */
  areas: Float32Array;
}

/** Faces that meet at less than this angle belong to one smooth surface. */
const CREASE = Math.cos((35 * Math.PI) / 180);

/**
 * Turns values per face into values at the corners, the mean of the faces around a vertex, so
 * that a smooth surface shows a smooth pressure. Edges, such as those of fins and of the base,
 * stay sharp in shade and colour.
 */
export function smoothCorners({ vertices, faces, cp }: FlowSurface): Corners {
  const count = faces.length / 3;
  const positions = new Float32Array(9 * count);
  const areas = new Float32Array(count);
  const normal = new Float32Array(3 * count);
  for (let f = 0; f < count; f++) {
    for (let k = 0; k < 3; k++) positions.set(vertices.subarray(3 * faces[3 * f + k]!, 3 * faces[3 * f + k]! + 3), 9 * f + 3 * k);
    const p = positions.subarray(9 * f, 9 * f + 9);
    const [ax, ay, az] = [p[3]! - p[0]!, p[4]! - p[1]!, p[5]! - p[2]!];
    const [bx, by, bz] = [p[6]! - p[0]!, p[7]! - p[1]!, p[8]! - p[2]!];
    const n = [ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx];
    const size = Math.hypot(n[0]!, n[1]!, n[2]!);
    areas[f] = size / 2;
    normal.set(n.map((c) => c / (size || 1)), 3 * f);
  }

  // Faces around each vertex, as one list with a start per vertex.
  const start = new Uint32Array(vertices.length / 3 + 1);
  for (const v of faces) start[v + 1]!++;
  for (let v = 1; v < start.length; v++) start[v]! += start[v - 1]!;
  const next = start.slice();
  const around = new Uint32Array(faces.length);
  faces.forEach((v, corner) => (around[next[v]!++] = Math.floor(corner / 3)));

  const normals = new Float32Array(9 * count);
  const values = new Float32Array(3 * count);
  for (let corner = 0; corner < faces.length; corner++) {
    const f = Math.floor(corner / 3);
    let [x, y, z, sum, weight] = [0, 0, 0, 0, 0];
    for (let i = start[faces[corner]!]!; i < start[faces[corner]! + 1]!; i++) {
      const g = around[i]!;
      const along = normal[3 * f]! * normal[3 * g]! + normal[3 * f + 1]! * normal[3 * g + 1]! + normal[3 * f + 2]! * normal[3 * g + 2]!;
      if (g !== f && along < CREASE) continue;
      const w = areas[g]!;
      x += w * normal[3 * g]!;
      y += w * normal[3 * g + 1]!;
      z += w * normal[3 * g + 2]!;
      const value = cp ? cp[g]! : NaN;
      if (!Number.isNaN(value)) [sum, weight] = [sum + w * value, weight + w];
    }
    const size = Math.hypot(x, y, z) || 1;
    normals.set([x / size, y / size, z / size], 3 * corner);
    values[corner] = weight > 0 ? sum / weight : NaN;
  }
  return { positions, normals, values, areas };
}

/** More values than this are sampled. */
const ENOUGH = 50_000;

/** The value that `share` of all weight stays below; NaN is left out. Keeps a hot spot from deciding a colour scale. */
export function quantile(values: ArrayLike<number>, share: number, weights?: ArrayLike<number>): number {
  const stride = Math.ceil(values.length / ENOUGH);
  const known = Array.from({ length: Math.ceil(values.length / (stride || 1)) }, (_, k) => ({ value: values[k * stride]!, weight: weights?.[k * stride] ?? 1 })).filter((v) => Number.isFinite(v.value));
  known.sort((a, b) => a.value - b.value);
  const total = known.reduce((sum, v) => sum + v.weight, 0);
  let below = 0;
  for (const { value, weight } of known) {
    below += weight;
    if (below >= share * total) return value;
  }
  return NaN;
}
