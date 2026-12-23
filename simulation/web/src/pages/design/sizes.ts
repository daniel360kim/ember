import type { Placement } from "../../api/specs";
import type { BodyComponent, Part } from "../../api/types";
import { clean } from "../../lib/units";

/** Extents inside a parent, m from its aft end: [aft, fore]. */
export type Span = readonly [aft: number, fore: number];

/** Extent of a part along the axis, which its placement refers to. Mirrors ember_sim.geometry.parts.axial_length. */
export function axialLength(part: Part): number {
  switch (part.type) {
    case "fin_set":
      return part.shape === "freeform" && part.points ? Math.max(...part.points.filter(([, y]) => y <= 1e-9).map(([x]) => x), 0) : part.root_chord;
    case "launch_lug":
      return part.spacing === null ? part.count * part.length : (part.count - 1) * part.spacing + part.length;
    case "rail_buttons":
      return part.spacing + part.diameter;
    case "bulkhead":
      return (part.count - 1) * part.spacing + part.thickness;
    case "parachute":
      return part.packed_length;
    case "streamer":
      return part.width;
    default:
      return part.length;
  }
}

/** Where a part sits in a parent of this length. */
export function spanInside(part: Part, room: number): Span {
  const length = axialLength(part);
  const { anchor, offset } = part.placement;
  const aft = offset + { aft: 0, middle: (room - length) / 2, fore: room - length }[anchor];
  return [aft, aft + length];
}

/** The same place measured from another anchor. */
export function reanchor({ anchor, offset }: Placement, to: Placement["anchor"], length: number, room: number): Placement {
  const base = { aft: 0, middle: (room - length) / 2, fore: room - length };
  return { anchor: to, offset: clean(Math.round((offset + base[anchor] - base[to]) * 1e6) / 1e6) };
}

const GAP = 0.005;
const tidy = (metres: number): number => Math.round(metres * 1000) / 1000;

/**
 * A free place for something `length` long: the first gap from the given end that takes it, or
 * right at that end when there is none.
 */
export function placeInside(length: number, room: number, taken: readonly Span[], from: "fore" | "aft"): Placement {
  // Measured from the wanted end, so that both directions are the same search.
  const mirrored = from === "fore" ? taken.map(([a, b]): Span => [room - b, room - a]) : taken;
  let start = from === "fore" && length < 0.8 * room ? Math.min(0.02, (room - length) / 2) : 0;
  const first = start;
  for (const [a, b] of [...mirrored].sort((p, q) => p[0] - q[0])) {
    if (b <= start) continue;
    if (a >= start + length) break;
    start = b + GAP;
  }
  if (start + length > room) start = first;
  return { anchor: from, offset: from === "fore" ? -tidy(start) : tidy(start) };
}

/** Outer diameters at the two ends of a body component. */
export function endDiameters(c: BodyComponent): { fore: number; aft: number } {
  if (c.type === "transition") return { fore: c.fore_diameter, aft: c.aft_diameter };
  return { fore: c.type === "nose_cone" ? 0 : c.diameter, aft: c.diameter };
}

/** Diameter of the room inside a body component. */
export function boreOf(c: BodyComponent): number {
  const outer = c.type === "transition" ? Math.min(c.fore_diameter, c.aft_diameter) : c.diameter;
  return Math.max(outer - 2 * (c.wall_thickness ?? 0), 0);
}
