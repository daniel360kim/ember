import { clean } from "../../lib/units";

type Position = [x: number, y: number];

/** Usual arrangements: motors on a ring, some with one in the middle. */
const PATTERNS: Record<string, { ring: number; middle: boolean }> = {
  "2": { ring: 2, middle: false }, "3": { ring: 3, middle: false }, "4": { ring: 4, middle: false }, "5": { ring: 4, middle: true }, "7": { ring: 6, middle: true },
};

export const CLUSTERS = [
  { value: "1", label: "One motor" },
  { value: "2", label: "2 side by side" },
  { value: "3", label: "3 in a triangle" },
  { value: "4", label: "4 in a square" },
  { value: "5", label: "5, one in the middle" },
  { value: "7", label: "7, one in the middle" },
  { value: "custom", label: "Placed by hand" },
];

function arrange({ ring, middle }: { ring: number; middle: boolean }, radius: number): Position[] {
  const round = (v: number) => clean(Math.round(v * 1e5) / 1e5);
  const around = Array.from({ length: ring }, (_, i): Position => {
    const angle = (2 * Math.PI * i) / ring;
    return [round(radius * Math.cos(angle)), round(radius * Math.sin(angle))];
  });
  return middle ? [[0, 0], ...around] : around;
}

/** Positions of a pattern whose neighbouring motors are `pitch` apart, m. */
export function clusterOf(pattern: string, pitch: number): Position[] {
  const p = PATTERNS[pattern];
  if (!p) return [[0, 0]];
  const radius = pitch / (2 * Math.sin(Math.PI / p.ring));
  return arrange(p, Math.ceil((p.middle ? Math.max(radius, pitch) : radius) * 1e5 - 1e-6) / 1e5);
}

/** The pattern that positions follow, "custom" when it is none of the usual ones. */
export function patternOf(positions: readonly (readonly [number, number])[]): string {
  if (positions.length === 1 && Math.hypot(...positions[0]!) < 1e-6) return "1";
  const count = String(positions.length);
  const pattern = PATTERNS[count];
  if (!pattern) return "custom";
  const expected = arrange(pattern, Math.max(...positions.map((p) => Math.hypot(...p))));
  return positions.every((p, i) => Math.hypot(p[0] - expected[i]![0], p[1] - expected[i]![1]) < 3e-5) ? count : "custom";
}
