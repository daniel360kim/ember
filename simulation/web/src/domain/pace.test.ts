import { expect, test } from "vitest";
import { guessText } from "./pace";

test("a guess is no more exact than it can be", () => {
  const each = 0.1;
  expect([10, 420, 1200, 14_000, 40_000, 100_000].map((flights) => guessText({ each, rest: 0 }, flights))).toEqual(["about 10 s", "about 40 s", "about 2 min", "about 25 min", "about 65 min", "about 3 h"]);
  expect(guessText({ each, rest: 600 }, 10)).toBe("about 10 min");
  expect(guessText(null, 100)).toBeNull();
  expect(guessText({ each: NaN, rest: 0 }, 100)).toBeNull();
});
