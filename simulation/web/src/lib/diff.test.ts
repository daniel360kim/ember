import { expect, test } from "vitest";
import { differences } from "./diff";

test("lists what differs, by path", () => {
  const a = { name: "a", algorithm: { type: "shac", gamma: 0.99 }, hidden: [64, 64], seed: 0 };
  const b = { name: "b", algorithm: { type: "ppo", gamma: 0.99, clip: 0.2 }, hidden: [64, 64], seed: 0 };
  expect(differences([a, b], ["name"])).toEqual([
    { path: "algorithm.type", values: ["shac", "ppo"] },
    { path: "algorithm.clip", values: [undefined, 0.2] },
  ]);
  expect(differences([a, a])).toEqual([]);
  expect(differences([{ hidden: [64] }, { hidden: [32] }])).toEqual([{ path: "hidden", values: [[64], [32]] }]);
});
