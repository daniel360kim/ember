/** Silhouette of a component seen from the side: body z to the right, body x upwards. */
export interface Outline {
  /** Stations in ascending order, m. */
  z: number[];
  /** Upper and lower edge at each station, m from the axis. */
  top: number[];
  bottom: number[];
}

/**
 * Projection of a triangle mesh, as one outline per separate piece along the axis. Tubes have
 * no vertices between their ends, so the edges of the triangles are followed, not the corners.
 */
export function outlinesOf(vertices: ArrayLike<number>, faces: ArrayLike<number>, bins = 160): Outline[] {
  let [min, max] = [Infinity, -Infinity];
  for (let i = 2; i < vertices.length; i += 3) {
    min = Math.min(min, vertices[i]!);
    max = Math.max(max, vertices[i]!);
  }
  if (!(max > min)) return [];
  const step = (max - min) / bins;
  const top = new Array<number>(bins + 1).fill(-Infinity);
  const bottom = new Array<number>(bins + 1).fill(Infinity);
  const mark = (bin: number, x: number) => {
    top[bin] = Math.max(top[bin]!, x);
    bottom[bin] = Math.min(bottom[bin]!, x);
  };
  for (let f = 0; f < faces.length; f += 3) {
    for (let k = 0; k < 3; k++) {
      const a = 3 * faces[f + k]!;
      const b = 3 * faces[f + ((k + 1) % 3)]!;
      const [low, high] = vertices[a + 2]! <= vertices[b + 2]! ? [a, b] : [b, a];
      const [z0, z1] = [(vertices[low + 2]! - min) / step, (vertices[high + 2]! - min) / step];
      // The ends count for the nearest station, so that a thin ring is not lost between two.
      mark(Math.round(z0), vertices[low]!);
      mark(Math.round(z1), vertices[high]!);
      for (let bin = Math.ceil(z0); bin <= z1; bin++) if (z1 > z0) mark(bin, vertices[low]! + ((vertices[high]! - vertices[low]!) * (bin - z0)) / (z1 - z0));
    }
  }
  const pieces: Outline[] = [];
  let piece: Outline | null = null;
  for (let bin = 0; bin <= bins; bin++) {
    if (top[bin]! < bottom[bin]!) {
      piece = null;
      continue;
    }
    if (!piece) pieces.push((piece = { z: [], top: [], bottom: [] }));
    piece.z.push(min + bin * step);
    piece.top.push(top[bin]!);
    piece.bottom.push(bottom[bin]!);
  }
  return pieces;
}
