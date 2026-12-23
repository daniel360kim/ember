import { expect, test } from "vitest";
import { change } from "./KeyFigures";

test("a difference is as precise as the value next to it", () => {
  expect(change(394.93, 385.03, 4)).toBe("+9.9");
  expect(change(1.888, 1.932, 3)).toBe("-0.04");
  expect(change(791, 771, 4)).toBe("+20");
  expect(change(1.8841, 1.8839, 3)).toBeUndefined();
  expect(change(0, 0.5, 2)).toBe("-0.50");
});
