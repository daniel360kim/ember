import { expect, test } from "vitest";
import type { Steering } from "../../api/types";
import { angleHeld, gainNeeded, gustHeld, verdict, windAngle, windLimit } from "./steering";

/** Aerodynamic moment 1e-4 v^2, gimbal moment 0.1: equal at 31.6 m/s. */
const speed = Array.from({ length: 41 }, (_, i) => i);
const unstable: Steering = {
  mount: "main", pivot: 0.07, speed, aero: speed.map((v) => 1e-4 * v * v), gimbal: speed.map(() => 0.1), reach_deg: 5, top_speed: 30, balance_speed: 31.6, min_gain: 0.9, max_incidence_deg: 5 / 0.9, growth_rate: 7,
};

test("the gain grows with the square of the airspeed, the angle held falls with it", () => {
  expect(gainNeeded(unstable)[20]).toBeCloseTo(0.4);
  expect(angleHeld(unstable)[20]).toBeCloseTo(12.5);
  expect(angleHeld(unstable)[0]).toBeNull(); // at rest there is nothing to balance
});

test("a side wind sets the speed limit where its angle exceeds what is held", () => {
  expect(windAngle([0, 10], 10)).toEqual([90, 45]);
  // atan(w / v) = limit * 0.1 / (1e-4 v^2), about v = limit * 0.1 / (1e-4 w) for small angles
  const limit = windLimit(unstable, 3)!;
  expect(limit).toBeGreaterThan(27);
  expect(limit).toBeLessThan(30);
  expect(windLimit(unstable, 0.5)).toBeNull();
  expect(gustHeld(unstable)).toBeCloseTo(30 * Math.tan((5 / 0.9) * (Math.PI / 180)));
});

test("the verdict tells the cases apart", () => {
  expect(verdict(unstable)).toMatchObject({ tone: "warn" });
  expect(verdict({ ...unstable, max_incidence_deg: 9 })).toMatchObject({ tone: "ok" });
  expect(verdict({ ...unstable, max_incidence_deg: 1 })).toMatchObject({ tone: "danger" });
  expect(verdict({ ...unstable, gimbal: speed.map(() => -0.1), min_gain: null }).title).toMatch("wrong way");
  expect(verdict({ ...unstable, min_gain: 0, max_incidence_deg: null }).title).toMatch("stable by itself");
  expect(verdict({ ...unstable, min_gain: null, top_speed: null, max_incidence_deg: null }).advice).toMatch("31.6 m/s");
  expect(verdict(unstable).figures).toMatch("gain above 0.9, and full deflection balances the air up to 5.6° angle of attack.");
});
