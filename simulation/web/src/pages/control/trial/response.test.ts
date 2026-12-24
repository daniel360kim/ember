import { expect, test } from "vitest";
import { flightOf } from "../../../test/flight";
import { responseOf } from "./response";

const RAD = Math.PI / 180;

/** A rocket that leans east by these angles, one every tenth of a second, off the pad after the first. */
const leaning = (angles: number[], command: number[]) =>
  flightOf({
    time: angles.map((_, i) => 0.1 * i),
    channels: {
      quaternion: angles.map((a) => [0, Math.sin((a * RAD) / 2), 0, Math.cos((a * RAD) / 2)]), tilt: angles.map((a) => [Math.abs(a) * RAD]),
      gimbal: command.map((c) => [0.5 * c * RAD, 0]), gimbal_command: command.map((c) => [c * RAD, 0]),
    },
    events: [["liftoff", 0.1]],
  });

test("reads lean, settling and nozzle off a flight", () => {
  const response = responseOf(leaning([5, 4, 2, -1.5, -0.5, 0.2, 0.1], [0, -7, -3, 2, 0, 0, 0]), 5, 0.45);
  expect([...response.lean].map((v) => Number(v.toFixed(2)))).toEqual([5, 4, 2, -1.5, -0.5, 0.2, 0.1]);
  expect(response.overshoot).toBeCloseTo(1.5);
  expect(response.gusted).toBeCloseTo(0.2);
  expect(response.settled).toBeCloseTo(0.4);
  expect(response.deflection).toBe(5);
  expect(response.atStop).toBeCloseTo(1 / 6);
  expect(response.nozzle[2]).toBeCloseTo(-1.5);
  expect(response.lostAt).toBeNull();
});

test("a rocket that turns over is lost, and has not settled", () => {
  const response = responseOf(leaning([3, 10, 30, 60, 80], [0, -5, -5, -5, -5]), 5, Infinity);
  expect(response.lostAt).toBeCloseTo(0.3);
  expect(response.settled).toBeNull();
});
