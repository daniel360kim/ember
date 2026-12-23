import { expect, test } from "vitest";
import { score } from "./search";

test("every word has to appear, and word starts rank higher", () => {
  expect(score("Open vehicle Atlas", "atlas open")).toBeGreaterThan(0);
  expect(score("Open vehicle Atlas", "atlas x")).toBe(0);
  expect(score("Runs", "run")).toBeGreaterThan(score("Overrun check", "run"));
  expect(score("Add fin set", "fin")).toBeGreaterThan(score("Define wind", "fin"));
  expect(score("anything", "")).toBe(1);
});
