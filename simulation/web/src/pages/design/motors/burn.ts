import type { Grain, GrainMotor } from "../../../api/specs";
import type { GrainMotorResult, GrainSection } from "../../../api/types";
import { interpolate, locate } from "../../../lib/sample";

/** What is left of the propellant while a motor burns, for drawing it. The numbers come from the server. */

export interface GrainPiece {
  /** Index in `grains`. */
  kind: number;
  /** Ends of what is left, m from the aft end of the motor. */
  aft: number;
  fore: number;
}

const burningEnds = (grain: Grain): number => (grain.geometry === "endburner" ? 1 : 2 - grain.inhibited_ends);

/** Where every grain of the stack is once each burning surface has receded by `depth`. Mirrors ember_sim.propulsion.ballistics. */
export function piecesAt(motor: GrainMotor, depth: number): GrainPiece[] {
  const grains = motor.grains.flatMap((grain, kind) => Array.from({ length: grain.count }, () => ({ grain, kind })));
  const total = grains.reduce((sum, { grain }) => sum + grain.length, 0) + motor.grain_spacing * (grains.length - 1);
  let fore = (motor.grain_position ?? motor.case_length / 2) + total / 2;
  return grains.map(({ grain, kind }) => {
    const ends = burningEnds(grain);
    const aft = fore - grain.length;
    // One burning end is the aft one.
    const piece = { kind, aft: aft + (ends > 0 ? depth : 0), fore: fore - (ends > 1 ? depth : 0) };
    fore = aft - motor.grain_spacing;
    return piece.fore > piece.aft ? piece : { ...piece, fore: piece.aft };
  });
}

/** Burned depth at a time, m. */
export function depthAt(result: Pick<GrainMotorResult, "time" | "burned_depth">, time: number): number {
  return interpolate(result.burned_depth, 1, locate(result.time, time))[0]!;
}

/** Greatest distance from the port to the wall, m: when that much has burned, nothing is left of the section. */
export function webOf({ diameter, depth }: GrainSection): number {
  if (!depth) return Infinity;
  const n = depth.length;
  let web = 0;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (Math.hypot(j / (n - 1) - 0.5, i / (n - 1) - 0.5) <= 0.5) web = Math.max(web, depth[i]![j]!);
  return web || diameter;
}

/** The depth field sampled at the pixels of a square picture, m; NaN outside the grain. */
export function raster({ diameter, depth }: GrainSection, size: number): Float32Array {
  const out = new Float32Array(size * size).fill(NaN);
  const n = depth?.length ?? 2;
  for (let row = 0; row < size; row++) {
    const v = (row + 0.5) / size;
    for (let column = 0; column < size; column++) {
      const u = (column + 0.5) / size;
      if (Math.hypot(u - 0.5, v - 0.5) > 0.5) continue;
      if (!depth) {
        out[row * size + column] = diameter; // never reached from the side
        continue;
      }
      const [x, y] = [u * (n - 1), (1 - v) * (n - 1)]; // rows of a picture go down, y goes up
      const [j, i] = [Math.min(n - 2, Math.floor(x)), Math.min(n - 2, Math.floor(y))];
      const [fx, fy] = [x - j, y - i];
      const [a, b] = [depth[i]!, depth[i + 1]!];
      out[row * size + column] = (1 - fy) * ((1 - fx) * a[j]! + fx * a[j + 1]!) + fy * ((1 - fx) * b[j]! + fx * b[j + 1]!);
    }
  }
  return out;
}
