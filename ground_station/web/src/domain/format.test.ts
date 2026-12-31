import { expect, test } from "vitest";
import type { Phase } from "../api/types";
import { clockTime, digits, fileSize, lasted, QUANTITIES, show, sinceLaunch } from "./format";
import { FLIGHT_PHASES, inFlight, isHot, phaseCode, phaseOf, PHASES } from "./phases";

test("phases have words, an order and numbers", () => {
  expect(FLIGHT_PHASES.map((p) => PHASES[p].word)).toEqual(["Idle", "Armed", "Boost", "Coast", "Apogee", "Descent", "Landed"]);
  expect([...FLIGHT_PHASES, "ERROR" as Phase].map(phaseCode)).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
  expect(phaseOf(2)).toBe("BOOST");
  expect(phaseOf(NaN)).toBeNull();
  expect(phaseOf(99)).toBeNull();
  // On the ground after a flight it is still armed: somebody walks towards it.
  expect(isHot("LANDED")).toBe(true);
  expect(isHot("IDLE")).toBe(false);
  expect(isHot(null)).toBe(false);
  expect(inFlight("ARMED")).toBe(false);
});

test("numbers have the same digits all the time, and no value is a dash", () => {
  expect(digits(12, "altitude")).toBe("12.0");
  expect(digits(-0.04, "altitude")).toBe("0.0");
  expect(digits(null, "altitude")).toBe("–");
  expect(digits(NaN, "volts")).toBe("–");
  expect(show(3.44, "angle")).toBe("3.4°");
  expect(show(12, "altitude")).toBe("12.0 m");
  expect(show(undefined, "altitude")).toBe("–");
  expect(show(0.123, "nozzle")).toBe("0.12°");
  expect(Object.values(QUANTITIES).every((q) => q.width > q.decimals)).toBe(true);
});

test("times", () => {
  expect([0, 59.99, 60, 725, 3723].map(clockTime)).toEqual(["0:00", "0:59", "1:00", "12:05", "1:02:03"]);
  expect(clockTime(null)).toBe("–");
  expect([1.26, 59.94, 75].map(lasted)).toEqual(["1.3 s", "59.9 s", "1:15"]);
  expect([3.24, -2].map(sinceLaunch)).toEqual(["T+3.2 s", "T−2.0 s"]);
  expect([900, 151_200, 2_500_000].map(fileSize)).toEqual(["900 B", "151.2 kB", "2.5 MB"]);
});
