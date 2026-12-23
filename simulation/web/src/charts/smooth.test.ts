import { expect, test } from "vitest";
import { smooth } from "./smooth";

test("starts at the first value and settles on a constant", () => {
  expect(smooth([4, 4, 4], 0.9)).toEqual([4, 4, 4].map(() => expect.closeTo(4, 12)));
  const [first, second] = smooth([0, 10], 0.5);
  expect(first).toBe(0);
  expect(second).toBeCloseTo(20 / 3, 12);
  expect(smooth([1, 2], 0)).toEqual([1, 2]);
});
