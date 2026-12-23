import { expect, test } from "vitest";
import schemas from "../../../mock/fixtures/schemas.json";
import { completeVehicle, VEHICLES } from "../../../mock/vehicles";
import type { JsonSchema, Part } from "../../api/types";
import { getIn } from "../../lib/path";
import { PALETTE, siteAt } from "./palette";
import { spanInside } from "./sizes";

const schema = schemas.vehicle as unknown as JsonSchema;
const atlas = VEHICLES.atlas!;
const known = { motors: [{ mount: "main", diameter: 0.029, length: 0.114 }], mass: 0.8 };
const add = (id: string, path: string, spec = atlas) => PALETTE.find((p) => p.id === id)!.add(siteAt(spec, schema, path, known));
const added = (id: string, path: string, spec = atlas) => {
  const edit = add(id, path, spec);
  return getIn(edit.spec, edit.path.split(".")) as Part;
};

test("everything on offer is complete and fits inside its parent", () => {
  const tube = atlas.stages[0]!.body[1]!;
  for (const item of PALETTE) {
    const site = siteAt(atlas, schema, "stages.0.body.1", known);
    if (item.blocked?.(site)) continue;
    const { spec, path } = item.add(site);
    const made = getIn(spec, path.split(".")) as Record<string, unknown>;
    for (const [field, value] of Object.entries(made)) expect(value, `${item.id}.${field}`).not.toBeUndefined();
    for (const field of ["length", "diameter", "mass", "thickness"]) if (field in made) expect(made[field], `${item.id}.${field}`).toBeTypeOf("number");
    if (!path.includes(".parts.") || item.id === "coupler") continue;
    const [aft, fore] = spanInside(made as unknown as Part, tube.length);
    expect(aft, item.id).toBeGreaterThanOrEqual(0);
    expect(fore, item.id).toBeLessThanOrEqual(tube.length);
  }
});

test("a part goes to the selected component, or to a tube if that does not suit it", () => {
  expect(added("ballast", "stages.0.body.0").parent).toBe("Nose cone");
  expect(added("fin_set", "stages.0.body.0").parent).toBe("Airframe");
  expect(added("battery", "stages.0.parts.0")).toMatchObject({ name: "battery", parent: "Airframe" });
  expect(added("bulkhead", "").parent).toBe("Airframe");
});

test("sizes follow the surroundings", () => {
  expect(added("bulkhead", "stages.0.body.1")).toMatchObject({ diameter: 0.087 });
  expect(added("centering_rings", "stages.0.body.1")).toMatchObject({ diameter: 0.087, inner_diameter: 0.0312, count: 2 });
  expect(added("launch_lug", "stages.0.body.1")).toMatchObject({ diameter: 0.008 }); // slides on a 1/4 in rod
  const chute = added("parachute", "stages.0.body.1") as Extract<Part, { type: "parachute" }>;
  expect(chute.diameter).toBeCloseTo(0.9);
  expect(chute.packed_diameter).toBeLessThan(0.087);
});

test("a tube continues the one it follows", () => {
  const tube = added("body_tube", "stages.0.body.1");
  expect(tube).toMatchObject({ diameter: 0.09, wall_thickness: 0.0015, material: "cardboard" });
  expect(add("body_tube", "stages.0.body.0").path).toBe("stages.0.body.1");
  expect(added("transition", "stages.0.body.1")).toMatchObject({ name: "boat tail", fore_diameter: 0.09, aft_diameter: 0.072 });
});

test("what makes no sense is refused with a reason", () => {
  const why = (id: string, path: string, spec = atlas) => PALETTE.find((p) => p.id === id)!.blocked!(siteAt(spec, schema, path, known));
  expect(why("nose_cone", "")).toMatch("nose cone");
  expect(why("gimbal", "stages.0.motors.0")).toMatch("main has it");
  const bare = completeVehicle({ name: "bare", stages: [{ name: "s", body: [{ type: "body_tube", name: "t", length: 0.5, diameter: 0.05 }] }] });
  expect(why("gimbal", "", bare)).toMatch("motor mount first");
  const mount = add("motor", "", bare);
  expect(getIn(add("gimbal", mount.path, mount.spec).spec, ["stages", 0, "motors", 0, "gimbal"])).toMatchObject({ pivot: 0.07, limit_deg: 5 });
  const cad = completeVehicle({ name: "cad", stages: [{ name: "s", cad: { file: "a.step" } }] });
  expect(why("body_tube", "", cad)).toMatch("CAD");
  expect(added("battery", "stages.0.cad", cad)).toMatchObject({ parent: null });
});
