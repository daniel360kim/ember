import { Vector3 } from "three";
import type { Container } from "../../api/emb1";
import type { FlowHeader } from "../../api/types";
import type { Vec3 } from "../../scene";

/** One solved flow (ember_sim.aero.solution.FlowSolution). Angles are in rad, positions in body axes, m. */
export interface Flow {
  source: string;
  mach: number;
  alpha: number;
  phi: number;
  ca: number | null;
  cn: number | null;
  cm: number | null;
  reynolds: number | null;
  /** Axial force coefficient by cause, as far as the solver tells them apart. */
  parts: Record<string, number>;
  info: Record<string, unknown>;
  surface: FlowSurface | null;
  slices: FlowSlice[];
  /** Convergence by quantity; every column has the same length. */
  history: Record<string, Float32Array>;
}

export interface FlowSurface {
  vertices: Float32Array;
  faces: Uint32Array;
  /** Pressure coefficient per face. */
  cp: Float32Array | null;
}

/** Quantities in a plane. The point in column i and row j is `origin + i du + j dv`. */
export interface FlowSlice {
  name: string;
  origin: Vec3;
  du: Vec3;
  dv: Vec3;
  columns: number;
  rows: number;
  /** Row by row; NaN where there is no flow. */
  fields: Record<string, { data: Float32Array; size: number }>;
}

export function toFlow({ header, arrays }: Container<FlowHeader>): Flow {
  const { source, mach, alpha, phi, ca, cn, cm, reynolds, ca_parts, info, slices, history } = header;
  const floats = (name: string) => Float32Array.from(arrays[name] ?? []);
  return {
    source, mach, alpha, phi, ca, cn, cm, reynolds, info, parts: ca_parts,
    surface: arrays.mesh_v && arrays.mesh_f ? { vertices: floats("mesh_v"), faces: Uint32Array.from(arrays.mesh_f), cp: arrays.cp ? floats("cp") : null } : null,
    slices: slices.flatMap(({ name, origin, du, dv, fields }, i) => {
      const shape = header.arrays[`s${i}_${fields[0]}`]?.shape;
      if (!shape) return [];
      const [rows = 0, columns = 0] = shape;
      return [{ name, origin, du, dv, rows, columns, fields: Object.fromEntries(fields.map((f) => [f, { data: floats(`s${i}_${f}`), size: header.arrays[`s${i}_${f}`]!.shape[2] ?? 1 }])) }];
    }),
    history: Object.fromEntries(history.map((name) => [name, floats(`h_${name}`)])),
  };
}

// --- slices ------------------------------------------------------------------------------------

/** Parallel slices, which one control moves through. */
export interface SliceSet {
  id: string;
  /** Cuts across the body axis; the others contain its direction. */
  across: boolean;
  /** Unit normal of the planes. */
  normal: Vec3;
  /** Ordered along the normal. */
  slices: FlowSlice[];
  /** Distance of each from the origin along the normal, m; for cuts across the body that is the station. */
  positions: number[];
}

export function sliceSets(slices: readonly FlowSlice[]): SliceSet[] {
  const sets = new Map<string, SliceSet>();
  for (const slice of slices) {
    const n = new Vector3(...slice.du).cross(new Vector3(...slice.dv)).normalize();
    const largest = [n.z, n.y, n.x].find((c) => Math.abs(c) > 0.5) ?? n.x;
    if (largest < 0) n.negate();
    const id = n.toArray().map((c) => (Math.round(c * 100) / 100 + 0).toFixed(2)).join();
    const set = sets.get(id) ?? { id, across: Math.abs(n.z) > 0.99, normal: n.toArray(), slices: [], positions: [] };
    set.slices.push(slice);
    sets.set(id, set);
  }
  for (const set of sets.values()) {
    const n = new Vector3(...set.normal);
    const at = (s: FlowSlice) => new Vector3(...s.origin).dot(n);
    set.slices.sort((a, b) => at(a) - at(b));
    set.positions = set.slices.map(at);
  }
  return [...sets.values()].sort((a, b) => Number(a.across) - Number(b.across));
}

// --- quantities --------------------------------------------------------------------------------

export type FlowQuantity = "cp" | "mach" | "speed" | "vorticity";

/** Pressure comes first: skin and slices then share one scale. */
export const FLOW_QUANTITIES: Record<FlowQuantity, { label: string; legend: string }> = {
  cp: { label: "Pressure", legend: "Pressure coefficient" },
  mach: { label: "Mach", legend: "Mach number" },
  speed: { label: "Speed", legend: "Speed / free stream" },
  vorticity: { label: "Vorticity", legend: "Vorticity" },
};

/** What the slices of a solution can show, in the order of FLOW_QUANTITIES. */
export function quantitiesIn(slices: readonly FlowSlice[]): FlowQuantity[] {
  const has = (...names: string[]) => slices.some((s) => names.some((name) => name in s.fields));
  return (Object.keys(FLOW_QUANTITIES) as FlowQuantity[]).filter((q) => (q === "speed" ? has("speed", "velocity") : has(q)));
}

/** One number per point: magnitudes for velocities, the part along the normal, which tells the sense of rotation, for vorticity. */
export function scalarField(slice: FlowSlice, quantity: FlowQuantity): Float32Array | null {
  const field = slice.fields[quantity] ?? (quantity === "speed" ? slice.fields.velocity : undefined);
  if (!field) return null;
  if (field.size === 1) return field.data;
  const { data } = field;
  const n = new Vector3(...slice.du).cross(new Vector3(...slice.dv)).normalize();
  return Float32Array.from({ length: data.length / 3 }, (_, i) => {
    const [x, y, z] = [data[3 * i]!, data[3 * i + 1]!, data[3 * i + 2]!];
    return quantity === "vorticity" ? x * n.x + y * n.y + z * n.z : Math.hypot(x, y, z);
  });
}

/** Velocity in the plane of a slice, in columns and rows per unit of time. */
export function planeVelocity({ fields, du, dv }: FlowSlice): Float32Array | null {
  const velocity = fields.velocity;
  if (velocity?.size !== 3) return null;
  const across = [du, dv].map((d) => {
    const squared = d[0] ** 2 + d[1] ** 2 + d[2] ** 2;
    return d.map((c) => c / squared) as Vec3;
  }) as [Vec3, Vec3];
  const { data } = velocity;
  const out = new Float32Array((2 * data.length) / 3);
  for (let i = 0; i < out.length / 2; i++) {
    for (const [k, d] of across.entries()) out[2 * i + k] = data[3 * i]! * d[0] + data[3 * i + 1]! * d[1] + data[3 * i + 2]! * d[2];
  }
  return out;
}

export const pointOf = ({ origin, du, dv }: FlowSlice, column: number, row: number): Vec3 =>
  [0, 1, 2].map((k) => origin[k]! + column * du[k]! + row * dv[k]!) as Vec3;

/** Bilinear value at a fractional column and row; null outside and where a corner has no value. */
export function sampleField(data: ArrayLike<number>, columns: number, rows: number, column: number, row: number): number | null {
  if (!(column >= 0 && row >= 0 && column <= columns - 1 && row <= rows - 1)) return null;
  const i = Math.min(Math.floor(column), columns - 2);
  const j = Math.min(Math.floor(row), rows - 2);
  const [s, t] = [column - i, row - j];
  const at = (a: number, b: number) => data[(j + b) * columns + i + a]!;
  const value = (1 - t) * ((1 - s) * at(0, 0) + s * at(1, 0)) + t * ((1 - s) * at(0, 1) + s * at(1, 1));
  return Number.isFinite(value) ? value : null;
}

/** Fills points without a value from their neighbours, one layer per pass, so that colours reach the surface that hides the gap. */
export function spread(values: Float32Array, columns: number, rows: number, passes: number): Float32Array {
  let field = values;
  for (let pass = 0; pass < passes; pass++) {
    const next = Float32Array.from(field);
    for (let j = 0; j < rows; j++) {
      for (let i = 0; i < columns; i++) {
        if (!Number.isNaN(field[j * columns + i]!)) continue;
        let [sum, count] = [0, 0];
        for (let b = Math.max(0, j - 1); b <= Math.min(rows - 1, j + 1); b++) {
          for (let a = Math.max(0, i - 1); a <= Math.min(columns - 1, i + 1); a++) {
            const v = field[b * columns + a]!;
            if (!Number.isNaN(v)) [sum, count] = [sum + v, count + 1];
          }
        }
        if (count > 0) next[j * columns + i] = sum / count;
      }
    }
    field = next;
  }
  return field;
}
