import { expect, test } from "vitest";
import { spread } from "./spread";

test("labels with room stay where they belong, others share what is missing", () => {
  expect(spread([50, 200, 400], 90, 0, 500)).toEqual([50, 200, 400]);
  expect(spread([100, 120], 90, 0, 500)).toEqual([65, 155]);
  expect(spread([100, 110, 300], 90, 0, 500)).toEqual([60, 150, 300]);
  expect(spread([100, 100, 130], 90, 0, 500)).toEqual([20, 110, 200]);
});

test("they do not leave the drawing", () => {
  expect(spread([0, 490], 90, 45, 455)).toEqual([45, 455]);
  expect(spread([480, 490], 90, 45, 455)).toEqual([365, 455]);
  expect(spread([], 90, 0, 100)).toEqual([]);
});
