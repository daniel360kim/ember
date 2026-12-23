import { expect, test } from "vitest";
import { CLUSTERS, clusterOf, patternOf } from "./cluster";

test("every pattern keeps motors apart and is recognised again", () => {
  for (const { value } of CLUSTERS.filter((c) => c.value !== "custom")) {
    const positions = clusterOf(value, 0.031);
    expect(positions).toHaveLength(Number(value));
    for (const [i, a] of positions.entries()) for (const b of positions.slice(i + 1)) expect(Math.hypot(a[0] - b[0], a[1] - b[1])).toBeGreaterThan(0.0309);
    expect(patternOf(positions)).toBe(value);
  }
  expect(clusterOf("2", 0.03)).toEqual([[0.015, 0], [-0.015, 0]]);
});

test("anything else is placed by hand", () => {
  expect(patternOf([[0.01, 0]])).toBe("custom");
  expect(patternOf([[0.015, 0], [-0.02, 0]])).toBe("custom");
  expect(patternOf([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0]])).toBe("custom");
});
