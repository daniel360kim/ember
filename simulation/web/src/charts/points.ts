import type { ScatterGroup } from "./ScatterChart";

/** A point in one of the groups of a chart. */
export interface Point {
  group: ScatterGroup;
  index: number;
}

/** Where it is, in stored values. */
export interface Place {
  x: number;
  y: number;
}

export const placeOf = ({ group, index }: Point): Place => ({ x: group.x[index]!, y: group.y[index]! });

const ARROWS: Record<string, { along: "x" | "y"; across: "x" | "y"; sign: number }> = {
  ArrowRight: { along: "x", across: "y", sign: 1 }, ArrowLeft: { along: "x", across: "y", sign: -1 }, ArrowUp: { along: "y", across: "x", sign: 1 }, ArrowDown: { along: "y", across: "x", sign: -1 },
};

export const isArrow = (key: string): boolean => key in ARROWS;

/**
 * The next point in the direction of an arrow key, however far it is to the side of it, and of those that are level the next one
 * across. So one arrow alone leads to every point on that side. Null if there is none.
 */
export function pointTowards(key: string, groups: readonly ScatterGroup[], from: Place, isShown: (place: Place) => boolean = () => true): Point | null {
  const { along, across, sign } = ARROWS[key]!;
  let next: { point: Point; ahead: number; aside: number } | null = null;
  for (const group of groups) {
    for (let index = 0; index < group.x.length; index++) {
      const [ahead, aside] = [sign * (group[along][index]! - from[along]), sign * (group[across][index]! - from[across])];
      if (Number.isNaN(aside) || !(ahead > 0 || (ahead === 0 && aside > 0)) || !isShown(placeOf({ group, index }))) continue;
      if (!next || ahead < next.ahead || (ahead === next.ahead && aside < next.aside)) next = { point: { group, index }, ahead, aside };
    }
  }
  return next && next.point;
}

/** The point at a place; the one on top if there are several. */
export function pointAt(groups: readonly ScatterGroup[], { x, y }: Place): Point | null {
  for (const group of groups.toReversed()) {
    for (let index = group.x.length - 1; index >= 0; index--) if (group.x[index] === x && group.y[index] === y) return { group, index };
  }
  return null;
}
