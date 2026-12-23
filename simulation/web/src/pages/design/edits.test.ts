import { expect, test } from "vitest";
import { completeVehicle } from "../../../mock/vehicles";
import type { Part } from "../../api/types";
import { addBody, attach, canAttach, duplicate, freeName, remove, rename, reorder, whyKept, whyNotNamed } from "./edits";
import { placeInside, reanchor, spanInside } from "./sizes";

const spec = completeVehicle({
  name: "rocket",
  stages: [
    {
      name: "upper",
      body: [
        { type: "nose_cone", name: "nose", length: 0.1, diameter: 0.05 },
        { type: "body_tube", name: "front", length: 0.3, diameter: 0.05 },
        { type: "body_tube", name: "rear", length: 0.5, diameter: 0.05 },
      ],
      parts: [
        { type: "mass", name: "battery", mass: 0.1, length: 0.06, parent: "front", placement: { anchor: "fore", offset: -0.05 } },
        { type: "fin_set", name: "fins", root_chord: 0.1 },
        { type: "parachute", name: "chute", parent: "front", trigger: { event: "burnout", after: "main" } },
      ],
      motors: [{ name: "main", motor: "Estes F15", gimbal: { pivot: 0.07 } }],
    },
    { name: "booster", body: [{ type: "body_tube", name: "can", length: 0.2, diameter: 0.05 }], motors: [{ name: "kick", motor: "Estes F15" }] },
  ],
});
const stage = (s: typeof spec) => s.stages[0]!;
const part = (s: typeof spec, name: string) => stage(s).parts.find((p) => p.name === name)!;

test("parts without a parent stay where they are when the stack changes", () => {
  const tail = { ...stage(spec).body[2]!, name: "tail can" };
  const added = addBody(spec, 0, 3, tail);
  expect(added.path).toBe("stages.0.body.3");
  expect(part(added.spec, "fins").parent).toBe("rear");
  expect(part(reorder(spec, "stages.0.body.2", 1).spec, "fins").parent).toBe("rear");
  expect(part(spec, "fins").parent).toBeNull();
  expect(reorder(spec, "stages.0.body.2", 3).spec).toBe(spec);
});

test("a body component takes its parts along when it goes", () => {
  const { spec: shorter, path } = remove(spec, "stages.0.body.2");
  expect(stage(shorter).parts.map((p) => p.name)).toEqual(["battery", "chute"]);
  expect(path).toBe("stages.0.body.1");
  expect(remove(spec, "stages.0.parts.0").path).toBe("stages.0.body.1");
  expect(whyKept(spec, "stages.1.body.0")).toMatch("at least one");
  expect(whyKept(spec, "stages.0")).toBeNull();
});

test("removing and renaming keep references right", () => {
  const without = remove(spec, "stages.0.motors.0").spec;
  expect((part(without, "chute") as Extract<Part, { type: "parachute" }>).trigger.after).toBeNull();
  const renamed = rename(rename(spec, "stages.0.motors.0", "sustainer"), "stages.0.body.1", "avionics bay");
  expect((part(renamed, "chute") as Extract<Part, { type: "parachute" }>).trigger.after).toBe("sustainer");
  expect(part(renamed, "battery").parent).toBe("avionics bay");
  expect(part(renamed, "fins").parent).toBeNull();
  expect(rename(spec, "stages.1", "kicker").stages[1]!.name).toBe("kicker");
});

test("names are unique in a stage", () => {
  expect(freeName(stage(spec), "battery")).toBe("battery 2");
  expect(freeName(stage(duplicate(spec, "stages.0.parts.0")!.spec), "battery 2")).toBe("battery 3");
  expect(whyNotNamed(spec, "stages.0.parts.0", "main")).toMatch("this name");
  expect(whyNotNamed(spec, "stages.0.parts.0", "battery")).toBeNull();
  expect(whyNotNamed(spec, "stages.0.parts.0", " ")).toMatch("needed");
  expect(whyNotNamed(spec, "stages.0", "booster")).toMatch("this name");
  expect(whyNotNamed(spec, "stages.1.body.0", "front")).toBeNull(); // another stage
});

test("copies do not lie on top of the original", () => {
  const { spec: twice, path } = duplicate(spec, "stages.0.parts.0")!;
  expect(path).toBe("stages.0.parts.3");
  expect(stage(twice).parts[3]).toMatchObject({ name: "battery 2", parent: "front", placement: { anchor: "fore", offset: -0.11 } });
  // At the tail there is no room behind it.
  expect(stage(duplicate(spec, "stages.0.parts.1")!.spec).parts[3]!.placement.offset).toBeCloseTo(0.1);
  expect(stage(duplicate(spec, "stages.0.motors.0")!.spec).motors[1]).toMatchObject({ name: "main 2", gimbal: null });
});

test("a part moves to another parent, also in another stage", () => {
  expect(canAttach(spec, "stages.0.parts.1", "stages.0.body.2")).toBe(false); // it is there already
  expect(canAttach(spec, "stages.0.parts.1", "stages.0.body.1")).toBe(true);
  expect(canAttach(spec, "stages.0.parts.1", "stages.0.motors.0")).toBe(false);
  const moved = attach(spec, "stages.0.parts.0", "stages.0.body.2").spec;
  expect(part(moved, "battery")).toMatchObject({ parent: "rear", placement: { anchor: "fore", offset: -0.05 } });
  const { spec: away, path } = attach(spec, "stages.0.parts.0", "stages.1.body.0");
  expect(stage(away).parts).toHaveLength(2);
  expect(path).toBe("stages.1.parts.0");
  expect(away.stages[1]!.parts[0]).toMatchObject({ name: "battery", parent: "can" });
});

test("a part that does not fit at the same place gets the next free one", () => {
  const deep = { ...part(spec, "battery"), placement: { anchor: "fore", offset: -0.4 } } as Part;
  const start = { ...spec, stages: [{ ...stage(spec), parts: [deep, ...stage(spec).parts.slice(1)] }, spec.stages[1]!] };
  const { spec: moved } = attach(start, "stages.0.parts.0", "stages.1.body.0");
  const [aft, fore] = spanInside(moved.stages[1]!.parts[0]!, 0.2);
  expect(aft).toBeGreaterThanOrEqual(0);
  expect(fore).toBeLessThanOrEqual(0.2);
});

test("measuring from another end does not move a part", () => {
  const battery = part(spec, "battery");
  for (const anchor of ["aft", "middle", "fore"] as const) {
    const placement = reanchor(battery.placement, anchor, 0.06, 0.3);
    expect(spanInside({ ...battery, placement } as Part, 0.3)[0]).toBeCloseTo(0.19);
  }
  expect(reanchor({ anchor: "aft", offset: 0.1 }, "fore", 0.05, 0.4)).toEqual({ anchor: "fore", offset: -0.25 });
});

test("free places avoid what is there", () => {
  expect(placeInside(0.05, 0.4, [], "fore")).toEqual({ anchor: "fore", offset: -0.02 });
  expect(placeInside(0.05, 0.4, [[0.3, 0.39]], "fore")).toEqual({ anchor: "fore", offset: -0.105 });
  expect(placeInside(0.05, 0.4, [[0, 0.1], [0.12, 0.2]], "aft")).toEqual({ anchor: "aft", offset: 0.205 });
  expect(placeInside(0.05, 0.1, [[0, 0.1]], "aft")).toEqual({ anchor: "aft", offset: 0 }); // no room at all
});
