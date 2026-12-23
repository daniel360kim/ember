import { expect, test } from "vitest";
import { analyze, completeVehicle, VEHICLES } from "../../../mock/vehicles";
import type { CadModel } from "../../api/specs";
import { asBody, inheritedMaterial, isUsed, isWeighedElsewhere, setPart } from "./cad";

const model = completeVehicle({ name: "cad", stages: [{ name: "s", cad: { file: "cad/rocket.step" } }] }).stages[0]!.cad as CadModel;

test("what is known about a CAD part is set and cleared", () => {
  const known = setPart(setPart(model, "fin", { material: "plywood_birch", mass: 0.02 }), "motor", { used: false });
  expect(known).toMatchObject({ part_materials: { fin: "plywood_birch" }, part_masses: { fin: 0.02 }, ignore_parts: ["motor"] });
  expect(setPart(known, "motor", { used: false }).ignore_parts).toEqual(["motor"]);
  expect(setPart(setPart(known, "fin", { material: null, mass: null }), "motor", { used: true })).toEqual(model);
});

test("copies follow the first of them unless something is said about themselves", () => {
  const birch = setPart(model, "fin", { material: "plywood_birch" });
  const copy = { name: "fin 2", mass: 0.01, material: "plywood_birch" };
  expect(inheritedMaterial(birch, copy)).toBe("plywood_birch");
  expect(inheritedMaterial(birch, { ...copy, name: "fin" })).toBe("pla"); // that is what it goes back to
  expect(inheritedMaterial(model, { name: "bolt 2", mass: 0.01, material: "steel" })).toBe("steel"); // of its assembly
  const out = setPart(model, "fin", { used: false });
  expect(isUsed(out, copy, true)).toBe(false); // what the server is about to say
  expect(isUsed(out, copy, false)).toBe(true); // it was no copy after all
  expect(isUsed(out, { name: "fin 2" }, false)).toBe(false);
  expect(setPart(out, "fin 2", { used: true }).ignore_parts).toEqual([]);
  expect(isWeighedElsewhere(setPart(model, "fin", { mass: 0.02 }), { name: "fin 2", mass: 0.02, material: "" })).toBe(true);
});

test("a CAD body takes over from the drawn one without moving what is inside", () => {
  const atlas = VEHICLES.atlas!;
  const analysis = analyze(atlas);
  const { body, cad, parts, motors } = asBody(atlas, 0, model, analysis).stages[0]!;
  expect(body).toEqual([]);
  expect(cad).toBe(model);
  expect(motors).toBe(atlas.stages[0]!.motors);
  const battery = parts.find((p) => p.name === "Battery")!;
  expect(battery.parent).toBeNull();
  expect(battery.placement).toEqual({ anchor: "aft", offset: expect.closeTo(analysis.stations.Battery![0]) });
});
