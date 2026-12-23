import { expect, test } from "vitest";
import { completeVehicle } from "../../../mock/vehicles";
import { follow, mountNear, nodeOf, parentOf, pathOfName, placeOf, serverName, settle } from "./places";

const spec = completeVehicle({
  name: "two",
  stages: [
    {
      name: "upper",
      body: [{ type: "nose_cone", name: "nose", length: 0.1, diameter: 0.05 }, { type: "body_tube", name: "tube", length: 0.4, diameter: 0.05 }],
      parts: [{ type: "mass", name: "battery", mass: 0.1 }, { type: "parachute", name: "chute" }],
      motors: [{ name: "main", motor: "Estes F15", gimbal: { pivot: 0.07 } }],
    },
    { name: "booster", body: [{ type: "body_tube", name: "tube", length: 0.2, diameter: 0.05 }] },
    { name: "cad", cad: { file: "a.step" } },
  ],
});

test("paths name what they lead to", () => {
  expect(placeOf("")).toMatchObject({ kind: "vehicle" });
  expect(placeOf("stages.1")).toMatchObject({ kind: "stage", stage: 1 });
  expect(placeOf("stages.0.motors.0.gimbal")).toMatchObject({ kind: "gimbal", index: 0 });
  expect(placeOf("stages.2.cad.parts.nose.v2 (old)")).toMatchObject({ kind: "cad_part", stage: 2, name: "nose.v2 (old)" });
  expect(placeOf("stages.0.body.1.length")).toMatchObject({ kind: "vehicle" });
});

test("an error belongs to the closest node of the tree", () => {
  expect(nodeOf(spec, "stages.0.parts.1.trigger.delay")).toBe("stages.0.parts.1");
  expect(nodeOf(spec, "stages.0.motors.0.gimbal.pivot")).toBe("stages.0.motors.0.gimbal");
  expect(nodeOf(spec, "stages.0.motors.0.motor.time")).toBe("stages.0.motors.0");
  expect(nodeOf(spec, "stages.2.cad.part_masses.fin")).toBe("stages.2.cad");
  expect(nodeOf(spec, "stages.0.measured.mass")).toBe("stages.0");
  expect(nodeOf(spec, "avionics.imu.rate")).toBe("");
});

test("the selection follows a component by its name and stays when that is gone", () => {
  const { stages } = spec;
  const swapped = { ...spec, stages: [{ ...stages[0]!, parts: stages[0]!.parts.toReversed() }, ...stages.slice(1)] };
  expect(follow(swapped, "stages.0.parts.0", "battery")).toBe("stages.0.parts.1");
  expect(follow(spec, "stages.0.parts.0", "old name of the battery")).toBe("stages.0.parts.0");
  const emptied = { ...spec, stages: [{ ...stages[0]!, parts: [] }] };
  expect(follow(emptied, "stages.0.parts.0", "battery")).toBe("stages.0");
  expect(settle(emptied, "stages.1.body.0")).toBe("");
  expect(parentOf("stages.0.motors.0.gimbal")).toBe("stages.0.motors.0");
});

test("names of the server lead back to the component", () => {
  expect(serverName(spec, "stages.1.body.0")).toBe("booster/tube");
  expect(serverName(spec, "stages.0.motors.0.gimbal")).toBe("main");
  expect(serverName(spec, "stages.0")).toBeNull();
  expect(serverName(spec, "stages.2.cad.parts.battery")).toBe("cad/battery"); // the name is taken
  expect(pathOfName(spec, "booster/tube")).toBe("stages.1.body.0");
  expect(pathOfName(spec, "cad/battery", [[], [], ["battery", "fin"]])).toBe("stages.2.cad.parts.battery");
  expect(pathOfName(spec, "nothing")).toBeNull();
});

test("a mount that nobody names is the one that burns first, unless something near it is selected", () => {
  const motor = (name: string) => ({ name, motor: "Estes F15" });
  const two = completeVehicle({ name: "two", stages: [{ name: "upper", motors: [motor("a"), motor("b")] }, { name: "middle" }, { name: "booster", motors: [motor("c")] }] });
  expect(mountNear(two, "")).toBe("stages.2.motors.0");
  expect(mountNear(two, "stages.1")).toBe("stages.2.motors.0");
  expect(mountNear(two, "stages.0")).toBe("stages.0.motors.0");
  expect(mountNear(two, "stages.0.motors.1")).toBe("stages.0.motors.1");
  expect(mountNear(completeVehicle({ name: "none", stages: [{ name: "s" }] }), "stages.0")).toBeNull();
});
