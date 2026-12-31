import { expect, test } from "vitest";
import type { Gains } from "@/api/types";
import { INTEGRAL_LIMIT, nozzleAngle, rateAtLimit, tiltAtLimit, tiltsFor, timeToIntegral } from "./controller";

const RAD = Math.PI / 180;

/** Pid::Update and PidController::Update of the firmware for a lean about body y, line by line. Returns the angle of the nozzle in x. */
function firmware({ kp, ki, kd }: Gains, limit: number) {
  let integral = 0;
  let previous: number | null = null;
  return (tilt: number, dt: number): number => {
    const [w, x, y, z] = [Math.cos((tilt / 2) * RAD), 0, Math.sin((tilt / 2) * RAD), 0];
    const measurement = (2 * (w * y - x * z)) / RAD;
    const error = 0 - measurement;
    integral = Math.min(Math.max(integral + ki * error * dt, -INTEGRAL_LIMIT), INTEGRAL_LIMIT);
    const derivative = previous === null ? 0 : -(measurement - previous) / dt;
    previous = measurement;
    return Math.min(Math.max(kp * error + integral + kd * derivative, -limit), limit);
  };
}

test("the angle is that of the firmware, for any tilt and turn rate", () => {
  const gains = { kp: 0.8, ki: 0, kd: 0.15 };
  const dt = 1e-4;
  for (const [tilt, rate] of [[0, 0], [3, 0], [3, 12], [8, -30], [20, 0], [2, -60], [40, -100]] as const) {
    const update = firmware(gains, 5);
    update(tilt - rate * dt, dt);
    // The nozzle goes against the tilt.
    expect(-update(tilt, dt)).toBeCloseTo(nozzleAngle(gains, tilt, rate, 5), 2);
  }
});

test("ki has added all that it may after the time that is given", () => {
  const update = firmware({ kp: 0, ki: 0.1, kd: 0 }, 5);
  const time = timeToIntegral(0.1, 5)!;
  let angle = 0;
  for (let t = 0; t < 0.95 * time; t += 0.01) angle = update(5, 0.01);
  expect(-angle).toBeLessThan(INTEGRAL_LIMIT);
  for (let t = 0; t < 0.1 * time; t += 0.01) angle = update(5, 0.01);
  expect(-angle).toBe(INTEGRAL_LIMIT);
  expect(timeToIntegral(0, 5)).toBeNull();
});

test("where the nozzle meets its limit", () => {
  const tilt = tiltAtLimit(0.8, 5)!;
  expect(nozzleAngle({ kp: 0.8, ki: 0, kd: 0 }, tilt - 0.01, 0, 5)).toBeLessThan(5);
  expect(nozzleAngle({ kp: 0.8, ki: 0, kd: 0 }, tilt + 0.01, 0, 5)).toBe(5);
  expect(rateAtLimit(0.15, 5)).toBeCloseTo(33.33);
  expect([tiltAtLimit(0, 5), tiltAtLimit(0.05, 5), rateAtLimit(0, 5)]).toEqual([null, null, null]);
});

test("the curves have a point exactly at the corner", () => {
  const tilts = tiltsFor([{ gains: { kp: 0.8, ki: 0, kd: 0 }, rate: 0 }], 5, 20);
  const corner = tiltAtLimit(0.8, 5)!;
  expect(Math.min(...tilts.map((t) => Math.abs(t - corner)))).toBeLessThan(1e-5);
  expect(tilts).toEqual(tilts.toSorted((a, b) => a - b));
});
