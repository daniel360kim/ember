import { expect, test } from "vitest";
import { completeVehicle } from "../../../mock/vehicles";
import { notesOf } from "./notes";

const spec = completeVehicle({
  name: "rocket",
  stages: [
    { name: "upper", body: [{ type: "body_tube", name: "tube", length: 0.4, diameter: 0.05 }], parts: [{ type: "mass", name: "the pilot's seat", mass: 0.1 }] },
    { name: "lower", cad: { file: "cad/booster.step" }, motors: [{ name: "main", motor: "Estes F15" }] },
  ],
});
const at = (path: string, ...args: [string[], { path: string; message: string }[]?, (string | null)?]) => notesOf(spec, args[0], args[1] ?? [], args[2] ?? null, [[], ["skin"]]).get(path);

test("warnings go to the component they quote, without repeating its name", () => {
  expect(at("stages.0.body.0", ["'tube': the wall (30.0 mm) is thicker than the radius (25.0 mm), so it is solid"])).toEqual([
    { tone: "warn", text: "The wall (30.0 mm) is thicker than the radius (25.0 mm), so it is solid" },
  ]);
  expect(at("stages.0.parts.0", [`"the pilot's seat": reaches 80.0 mm from the axis`])![0]!.text).toBe("Reaches 80.0 mm from the axis");
  expect(at("stages.0.body.0", ["there is no nose cone; 'tube' ends in a flat face"])![0]!.text).toBe("There is no nose cone; 'tube' ends in a flat face");
  expect(at("stages.1.motors.0", ["'main' has no motor: no motor named 'Z9'"])).toHaveLength(1);
});

test("warnings about a stage, its CAD model or the whole vehicle", () => {
  expect(at("stages.0", ["stage 'upper': the measured CG lies outside the airframe"])![0]!.text).toBe("The measured CG lies outside the airframe");
  expect(at("stages.1.cad", ["cad/booster.step: 'skin' cannot be joined into a solid"])![0]!.text).toBe("'skin' cannot be joined into a solid");
  expect(at("stages.1.cad.parts.skin", ["'skin': something"])).toHaveLength(1);
  expect(at("", ["the aerodynamic database tunnel.json is left out: it is of another shape", "'nobody' is not here"])).toHaveLength(2);
});

test("errors name their field and silence warnings, which describe an older design", () => {
  const errors = [{ path: "stages.0.parts.0.placement.offset", message: "Input should be a valid number" }, { path: "stages.0.body.0", message: "it is odd" }];
  const notes = notesOf(spec, ["'tube': the wall is thick"], errors, null);
  expect(notes.get("stages.0.parts.0")).toEqual([{ tone: "danger", text: "Placement offset: Input should be a valid number" }]);
  expect(notes.get("stages.0.body.0")).toEqual([{ tone: "danger", text: "It is odd" }]);
  expect(at("stages.0.body.0", [], [], "'tube': cannot be built")).toEqual([{ tone: "danger", text: "Cannot be built" }]);
});
