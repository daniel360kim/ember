import { expect, test } from "vitest";
import { directionOf, gimbalTowards, limitWarning, meaningOf, sideOf, tiltOf, travelOf, workingRange } from "./angles";

const cal = { center: 96, ratio: 4, sign: 1 as 1 | -1, low: 60, high: 125 };
const XY = { kind: "xy", limit: 5 } as const;
const POLAR = { kind: "polar", limit: 7 } as const;

test("direction and tilt become x and y with the signs of the firmware, and come back", () => {
  expect(gimbalTowards(0, 7)).toEqual([7, 0]);
  expect(gimbalTowards(90, 7)).toEqual([0, -7]); // the end of the nozzle at +Y is a negative y
  expect(gimbalTowards(-90, 3)).toEqual([0, 3]);
  expect(gimbalTowards(180, 3)).toEqual([-3, 0]);
  for (const direction of [-135, -20, 15, 90, 170]) {
    const at = gimbalTowards(direction, 7);
    expect(tiltOf(at)).toBeLessThanOrEqual(7);
    expect(tiltOf(at)).toBeCloseTo(7, 1);
    expect(Math.abs(directionOf(at) - direction)).toBeLessThan(0.2);
  }
});

test("sides are in body axes", () => {
  expect(sideOf([9, 1])).toBe("towards +X");
  expect(sideOf([0, 4])).toBe("towards +Y");
  expect(sideOf([-5, 0])).toBe("towards −X");
  expect(sideOf([-3, -3])).toBe("between −X and −Y");
});

test("the working range is what the nozzle asks of the servo", () => {
  expect(workingRange(cal, travelOf("j6", XY))).toEqual([76, 116]);
  expect(workingRange({ ...cal, ratio: 1 }, travelOf("j6", POLAR))).toEqual([6, 186]);
  expect(travelOf("j7", POLAR)).toBe(7);
  expect(meaningOf("j7", "xy", { ...cal, sign: -1 }, 100)).toBe("y = -1.00°");
});

test("limits that leave the nozzle everything are fine", () => {
  expect(limitWarning("j6", XY, cal)).toBeNull();
  expect(limitWarning("j7", POLAR, { ...cal, ratio: 4.5, low: 50, high: 130 })).toBeNull();
});

test("limits that cut into the working range say towards which side", () => {
  expect(limitWarning("j6", XY, { ...cal, high: 106 })?.text).toContain("only 2.5° towards +X, not 5.0°");
  // Reversed, the upper limit is on the other side; and a positive y is the side −Y of the body.
  expect(limitWarning("j6", XY, { ...cal, sign: -1, high: 106 })?.text).toContain("towards −X");
  expect(limitWarning("j7", XY, { ...cal, high: 106 })?.text).toContain("towards −Y");
  expect(limitWarning("j6", XY, { ...cal, low: 90, high: 106 })?.text).toContain("2.5° towards +X and 1.5° towards −X");
  expect(limitWarning("j7", POLAR, { ...cal, high: 106 })?.text).toContain("only 2.5° to one side, not 7.0°");
});

test("a center outside the limits comes first", () => {
  expect(limitWarning("j6", XY, { ...cal, low: 100 })?.text).toContain("could not stand straight");
  expect(limitWarning("j6", XY, { ...cal, low: 130 })?.text).toBe("The lower limit has to be below the upper one.");
});

test("a rotation servo that does not turn all the way is no drama until much is missing", () => {
  const turn = { center: 90, ratio: 1, sign: 1 as const, low: 0, high: 180 };
  expect(limitWarning("j6", POLAR, turn)).toBeNull();
  // 170 deg for 180 commanded.
  expect(limitWarning("j6", POLAR, { ...turn, ratio: 180 / 170 })).toMatchObject({ tone: "neutral", text: expect.stringContaining("turns 170.0° of the 180° it needs. Towards the rest the nozzle points up to 10.0°") });
  expect(limitWarning("j6", POLAR, { ...turn, low: 20, high: 160 })?.tone).toBe("warn");
});
