import { describe, expect, it } from "vitest";
import {
  chuteLimits, chuteLines, fromGauge, fromRuler, judgeTravel, judgeTurn, leaningOf, lostOf, nozzleLine, nozzleRoom, planeOf, proposedLimits, reachOf, releasedBeyond, servoFor, tiltOf,
  toothWouldHelp, travelFor, turnedTo, turnToMeasure, type Numbers,
} from "./arithmetic";

const servo = (numbers: Partial<Numbers> = {}): Numbers => ({ center: 90, ratio: 1, sign: 1, low: 0, high: 180, ...numbers });

describe("travel", () => {
  it("goes about 4 degrees with a measured ratio, less far with a guessed one, and stays within the limits", () => {
    expect(travelFor(90, 5, true, [30, 150])).toBe(20);
    expect(travelFor(90, 6, false, [30, 150])).toBe(16);
    expect(travelFor(86.5, 5.2, true, [69, 111])).toBe(17);
  });

  it("gets the ratio from a gauge with signs, without signs, and from one that was not set to zero", () => {
    expect(judgeTravel(24, fromGauge(0, 5, -5))).toEqual({ ratio: 4.8, doubt: null });
    expect(judgeTravel(24, fromGauge(0, 5, 5))).toEqual({ ratio: 4.8, doubt: null });
    expect(judgeTravel(24, fromGauge(88.2, 93.2, 83.2)).ratio).toBeCloseTo(4.8, 3);
  });

  it("gets the same from a ruler", () => {
    const distance = 2 * 120 * Math.tan((5 * Math.PI) / 180);
    expect(fromRuler(distance, 120).total).toBeCloseTo(10, 6);
    expect(judgeTravel(24, fromRuler(distance, 120)).ratio).toBeCloseTo(4.8, 3);
  });

  it("does not believe everything", () => {
    expect(judgeTravel(16, fromGauge(0, 0.1, 0.1))).toMatchObject({ ratio: null, doubt: expect.stringContaining("hardly moved") });
    expect(judgeTravel(16, fromGauge(0, 88, 92))).toMatchObject({ ratio: null, doubt: expect.stringContaining("start from zero") });
    expect(judgeTravel(4, fromGauge(0, 8, 8)).ratio).toBeNull();
    expect(judgeTravel(16, fromGauge(0, 0.6, 0.6)).ratio).toBeNull();
    expect(judgeTravel(16, fromGauge(0, 4, 2))).toMatchObject({ ratio: 5.333, doubt: expect.stringContaining("4.0° to one side but 2.0°") });
  });
});

describe("limits", () => {
  it("leave the nozzle its travel and 1 degree more, within what the servo can do", () => {
    expect(proposedLimits(96.5, 4.8, 5)).toEqual([71.5, 121.5]);
    expect(proposedLimits(30, 5, 7)).toEqual([0, 66]);
    expect(proposedLimits(97, 5, 5, [60, 120])).toEqual([71, 120]);
    expect(nozzleRoom(servo({ center: 96.5, ratio: 4.8, low: 72.5, high: 122.5 }))).toEqual([5, expect.closeTo(5.417, 3)]);
  });
});

describe("rotation of a polar mount", () => {
  it("measures over a quarter turn where the servo gets that far, on the side with more room", () => {
    expect(turnToMeasure(servo({ center: 97, low: 4, high: 176 }))).toBe(90);
    expect(turnedTo(servo({ center: 97, low: 4, high: 176 }), 90)).toBe(7);
    expect(turnToMeasure(servo({ ratio: 1.06 }))).toBe(45);
    expect(turnedTo(servo({ ratio: 1.06 }), 45)).toBe(137.7);
  });

  it("gets the ratio from the turn", () => {
    expect(judgeTurn(-95.4, 90)).toEqual({ ratio: 1.06, doubt: null });
    expect(judgeTurn(60, 90).doubt).toContain("Look again");
    expect(judgeTurn(10, 90).ratio).toBeNull();
  });

  it("says which directions are reached, as the station does", () => {
    const reach = reachOf(servo({ center: 97, sign: -1, low: 4, high: 176 }));
    expect(reach).toEqual([-79, 93]);
    expect(lostOf(reach)).toBe(8);
    expect(lostOf(reachOf(servo()))).toBe(0);
    expect(lostOf(reachOf(servo({ ratio: 1.06 })))).toBeCloseTo(10.2, 1);
    expect(toothWouldHelp(servo({ center: 97 }))).toBe(false);
    expect(toothWouldHelp(servo({ center: 102 }))).toBe(true);
  });
});

describe("steering", () => {
  it("knows which servo to reverse", () => {
    expect([servoFor("xy", "x"), servoFor("xy", "y")]).toEqual(["j6", "j7"]);
    expect([servoFor("polar", "x"), servoFor("polar", "y")]).toEqual(["j7", "j6"]);
  });

  it("knows along which axis the rocket is leaned", () => {
    expect(leaningOf([0.5, -9])).toEqual({ axis: "y", side: -1, angle: 9 });
    expect(leaningOf([2, 0])).toBeNull();
    expect(leaningOf([9, 7])).toBeNull();
  });
});

it("releases the parachute with something to spare, to either side", () => {
  expect([releasedBeyond(30, 118.2), releasedBeyond(150, 62)]).toEqual([128.2, 52]);
  expect(chuteLimits(30, 128.2)).toEqual([27, 131.2]);
  expect(chuteLimits(178, 52)).toEqual([49, 180]);
});

it("sees what somebody next to the rocket would see", () => {
  expect(tiltOf([0, 3])).toBe(-3); // a positive y is a nozzle on the side of -y
  expect(tiltOf([-3, 0])).toBe(-3);
  expect(planeOf([0, -4])).toBe(90);
  expect(planeOf([-4, 0.0001])).toBeCloseTo(0, 1);
  expect(planeOf([0.1, 0])).toBeNull();
});

it("writes the lines for the source of the released firmware", () => {
  expect(nozzleLine(servo({ center: 96.5, ratio: 4.8 }), servo({ center: 84, ratio: 5.4, sign: -1 }))).toBe("AxisCal cal_x_{96.5f, 4.8f, 1.0f}, cal_y_{84.0f, 5.4f, -1.0f};");
  expect(chuteLines(32, 128.4)).toContain("DEPLOY_ANGLE_RELEASED = 128;");
});
