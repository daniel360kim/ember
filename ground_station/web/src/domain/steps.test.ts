import { expect, test } from "vitest";
import { decimalsOf, decimalsShown, readTyped, stepped, withUnit } from "./steps";

const DEG = { unit: "deg" };
const LIMITS = { min: 45, max: 135 };

test("steps end at a limit and say so", () => {
  expect(stepped(93.4, 0.1, LIMITS, DEG)).toEqual({ value: 93.5, message: null }); // and not 93.50000000000001
  expect(stepped(133, 5, LIMITS, DEG)).toEqual({ value: 135, message: "The limit is 135°" });
  expect(stepped(135, 1, LIMITS, DEG)).toEqual({ value: 135, message: "The limit is 135°" });
  // A value outside comes back, but does not go further out.
  expect(stepped(140, 1, LIMITS, DEG).value).toBe(140);
  expect(stepped(140, -1, LIMITS, DEG).value).toBe(135);
});

test("typed values are used or refused, never changed", () => {
  expect(readTyped("101.25", LIMITS, DEG)).toEqual({ value: 101.25, problem: null });
  expect(readTyped("200", LIMITS, DEG)).toEqual({ value: null, problem: "Must be at most 135°" });
  expect(readTyped("abc", LIMITS, DEG).problem).toBe("Not a number");
  expect(readTyped("", LIMITS, DEG).problem).toBe("Type a number");
  expect([1, 0.1, 0.25, 0.001].map(decimalsOf)).toEqual([0, 1, 2, 3]);
  expect(decimalsShown(93.4, 1)).toBe(1);
  expect(decimalsShown(101.25, 1)).toBe(2);
  expect(withUnit(2.5, { unit: "V" })).toBe("2.5 V");
});
