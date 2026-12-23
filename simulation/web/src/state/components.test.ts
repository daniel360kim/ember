import { expect, test } from "vitest";
import type { VehicleSpec } from "../api/specs";
import { componentNames } from "./components";

const stage = (name: string, ...names: string[]) => ({ name, body: names.map((n) => ({ name: n })), parts: [], motors: [] });

test("names repeated in a lower stage carry the stage", () => {
  const spec = { stages: [stage("sustainer", "tube", "fins"), stage("booster", "tube", "can"), stage("booster", "tube")] } as unknown as VehicleSpec;
  expect(componentNames(spec)).toEqual([{ tube: "tube", fins: "fins" }, { tube: "booster/tube", can: "can" }, { tube: "booster/tube 2" }]);
});
