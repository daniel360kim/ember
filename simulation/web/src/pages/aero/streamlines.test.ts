import { expect, test } from "vitest";
import { streamlines } from "./streamlines";

const [columns, rows] = [61, 31];
const grid = (velocity: (column: number, row: number) => [number, number]) =>
  Float32Array.from(Array.from({ length: columns * rows }, (_, i) => velocity(i % columns, Math.floor(i / columns))).flat());

test("uniform flow gives even lines from edge to edge, downstream", () => {
  const lines = streamlines(grid(() => [2, 0]), columns, rows, 3);
  expect(lines).toHaveLength(11);
  for (const line of lines) {
    expect(line[0]![0]).toBeLessThan(1);
    expect(line.at(-1)![0]).toBeGreaterThan(columns - 2);
  }
  const heights = lines.map((line) => line[0]![1]).sort((a, b) => a - b);
  heights.slice(1).forEach((h, i) => expect(h - heights[i]!).toBeCloseTo(3));
});

test("lines go around what has no flow, and fill the space behind it", () => {
  const inside = (c: number, r: number) => Math.abs(c - 20) < 5 && Math.abs(r - 15) < 5;
  const lines = streamlines(grid((c, r) => (inside(c, r) ? [NaN, NaN] : [1, 0])), columns, rows, 2);
  expect(lines.flat().some(([c, r]) => inside(c, r))).toBe(false);
  expect(lines.flat().some(([c, r]) => c > 30 && Math.abs(r - 15) < 1.5)).toBe(true);
});

test("a vortex is drawn as circles", () => {
  const lines = streamlines(grid((c, r) => [-(r - 15), c - 30]), columns, rows, 3);
  const long = lines.filter((line) => line.length > 60);
  expect(long.length).toBeGreaterThan(2);
  for (const line of long) {
    const radii = line.map(([c, r]) => Math.hypot(c - 30, r - 15));
    expect(Math.max(...radii) - Math.min(...radii)).toBeLessThan(0.15);
  }
});

test("cells that are not square do not change the spacing", () => {
  const lines = streamlines(grid(() => [1, 0]), columns, rows, 3, 2);
  const heights = lines.map((line) => line[0]![1]).sort((a, b) => a - b);
  expect(heights[1]! - heights[0]!).toBeCloseTo(1.5);
});
