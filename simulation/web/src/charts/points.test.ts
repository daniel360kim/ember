import { expect, test } from "vitest";
import { placeOf, pointAt, pointTowards } from "./points";

const groups = [
  { id: "crosses", label: "", x: [1, 3, NaN], y: [5, 1, 0] },
  { id: "dots", label: "", x: [2, 2, 1], y: [4, 2, 5] },
];
const walk = (key: string, from: { x: number; y: number }) => {
  const places = [];
  for (let point = pointTowards(key, groups, from); point; point = pointTowards(key, groups, placeOf(point))) places.push(placeOf(point));
  return places.map(({ x, y }) => `${x} ${y}`);
};

test("one arrow alone leads to every point on its side", () => {
  expect(walk("ArrowRight", { x: 0, y: 0 })).toEqual(["1 5", "2 2", "2 4", "3 1"]);
  expect(walk("ArrowLeft", { x: 9, y: 0 })).toEqual(["3 1", "2 4", "2 2", "1 5"]);
  expect(walk("ArrowUp", { x: 2, y: 2 })).toEqual(["2 4", "1 5"]);
  expect(walk("ArrowDown", { x: 2, y: 2 })).toEqual(["3 1"]);
});

test("what is out of sight is passed over, and of two in one place the upper one is meant", () => {
  expect(pointTowards("ArrowRight", groups, { x: 0, y: 0 }, ({ x }) => x > 2)).toEqual({ group: groups[0], index: 1 });
  expect(pointAt(groups, { x: 1, y: 5 })).toEqual({ group: groups[1], index: 2 });
  expect(pointAt(groups, { x: 1, y: 4 })).toBeNull();
});
