import { sampleField } from "./flow";

/** Points in columns and rows, in the direction of the flow. */
export type Streamline = [column: number, row: number][];

/** Length of a step, cells. */
const STEP = 0.4;
/** A line ends when it comes closer to another one than this, relative to the spacing. */
const TOO_CLOSE = 0.5;
/** Shorter pieces are clutter; lengths of a spacing. */
const SHORTEST = 4;
/** Enough to show a vortex without winding a line up in its core, rad. */
const MOST_TURNING = 2.4 * Math.PI;

/**
 * Lines along the velocity in a plane, about `spacing` cells apart everywhere: each new line
 * starts at that distance from those already there (Jobard & Lefer, 1997).
 *
 * `velocity` holds columns and rows per unit of time for every point, `aspect` the height of a
 * cell over its width.
 */
export function streamlines(velocity: Float32Array, columns: number, rows: number, spacing: number, aspect = 1): Streamline[] {
  const u = Float32Array.from({ length: columns * rows }, (_, i) => velocity[2 * i]!);
  const v = Float32Array.from({ length: columns * rows }, (_, i) => velocity[2 * i + 1]! * aspect);
  const height = (rows - 1) * aspect;
  const width = columns - 1;

  // Points of finished lines by square of the size of the spacing.
  const across = Math.ceil(width / spacing) + 1;
  const taken = Array.from({ length: across * (Math.ceil(height / spacing) + 1) }, (): [number, number][] => []);
  const square = (x: number, y: number) => [Math.floor(x / spacing), Math.floor(y / spacing)] as const;
  const isFree = (x: number, y: number, distance: number): boolean => {
    const [a, b] = square(x, y);
    for (let j = b - 1; j <= b + 1; j++) {
      for (let i = Math.max(0, a - 1); i <= Math.min(across - 1, a + 1); i++) {
        if (taken[j * across + i]?.some(([p, q]) => (p - x) ** 2 + (q - y) ** 2 < distance ** 2)) return false;
      }
    }
    return true;
  };

  /** Unit vector along the flow, or null where there is none. */
  const direction = (x: number, y: number): [number, number] | null => {
    const a = sampleField(u, columns, rows, x, y / aspect);
    const b = sampleField(v, columns, rows, x, y / aspect);
    if (a === null || b === null) return null;
    const speed = Math.hypot(a, b);
    return speed > 1e-9 ? [a / speed, b / speed] : null;
  };

  const trace = (x: number, y: number, sense: 1 | -1): [number, number][] => {
    const line: [number, number][] = [];
    let turning = 0;
    let before = direction(x, y);
    while (before && turning < MOST_TURNING) {
      const middle = direction(x + 0.5 * sense * STEP * before[0], y + 0.5 * sense * STEP * before[1]);
      if (!middle) break;
      x += sense * STEP * middle[0];
      y += sense * STEP * middle[1];
      const now = direction(x, y);
      if (!now || !isFree(x, y, TOO_CLOSE * spacing)) break;
      line.push([x, y]);
      turning += Math.abs(Math.atan2(before[0] * now[1] - before[1] * now[0], before[0] * now[0] + before[1] * now[1]));
      before = now;
    }
    return line;
  };

  const lines: Streamline[] = [];
  const grow = (x: number, y: number): [number, number][] | null => {
    if (!isFree(x, y, 0.98 * spacing) || !direction(x, y)) return null;
    const line = [...trace(x, y, -1).reverse(), [x, y] as [number, number], ...trace(x, y, 1)];
    if (line.length * STEP < SHORTEST * spacing) return null;
    for (const [p, q] of line) {
      const [a, b] = square(p, q);
      taken[b * across + a]!.push([p, q]);
    }
    lines.push(line.map(([p, q]) => [p, q / aspect]));
    return line;
  };

  // From the upstream edge first: there the flow is even, and so are the lines.
  const edge = (length: number) => Array.from({ length: Math.floor(length / spacing) + 1 }, (_, i) => ((length % spacing) / 2) + i * spacing);
  const rim: [number, number, number, number][] = [
    ...edge(height).flatMap((y): [number, number, number, number][] => [[0, y, 1, 0], [width, y, -1, 0]]),
    ...edge(width).flatMap((x): [number, number, number, number][] => [[x, 0, 0, 1], [x, height, 0, -1]]),
  ];
  const inflow = rim.filter(([x, y, nx, ny]) => {
    const d = direction(x, y);
    return d !== null && d[0] * nx + d[1] * ny > 0.5;
  });
  const waiting = [...inflow, [width / 2, height / 2] as const].flatMap(([x, y]) => grow(x, y) ?? []);
  for (let i = 0; i < waiting.length; i += Math.max(1, Math.round(spacing / STEP / 2))) {
    const [x, y] = waiting[i]!;
    const d = direction(x, y);
    if (!d) continue;
    for (const side of [1, -1]) waiting.push(...(grow(x - side * spacing * d[1], y + side * spacing * d[0]) ?? []));
  }
  return lines;
}
