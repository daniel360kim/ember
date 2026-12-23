import { expect, test } from "vitest";
import type { VehicleSpec } from "../api/specs";
import { motorsOf } from "./motors";

test("pivots are given in the assembled stack", () => {
  const stage = (name: string, tube: string, gimbal: object | null) => ({ name, body: [{ name: tube }], parts: [], motors: [{ name: "main", positions: [[0, 0]], gimbal }] });
  const spec = { stages: [stage("sustainer", "upper", { pivot: 0.09 }), stage("booster", "lower", null)] } as unknown as VehicleSpec;
  expect(motorsOf(spec, { upper: [0.8, 1.6], lower: [0, 0.8] })).toEqual([
    { name: "main", stage: 0, pivot: 0.89, positions: [[0, 0]] },
    { name: "booster/main", stage: 1, pivot: null, positions: [[0, 0]] },
  ]);
});
