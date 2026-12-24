import { expect, test } from "vitest";
import { resultOf, successText } from "./training";

test("a training says what its flights have done", () => {
  const best = { iteration: 5, cost: 1, success_rate: 0.972, tilt_mean: 1, tilt_p95: 2, tilt_final: 1 };
  expect(successText(resultOf({ summary: { goal: "held", best } }))).toBe("97.2 % held");
  expect(successText(resultOf({ summary: { goal: "landed", best } }))).toBe("97.2 % landed");
  expect(successText(resultOf({ summary: { best } }))).toBe("97.2 % reach the goal"); // an older one, which may have been about either
  expect(successText(resultOf({ summary: {} }))).toBe("");
});
