import { expect, test } from "vitest";
import { crossingsOf } from "./bode";

/** Rate and tilt feedback around an unstable rocket with a delay: (kp + kd s) g e^(-Ts) / (s^2 - mu). */
function rocket(kp: number, kd: number, late: number, g = 90, mu = 25) {
  const frequency = Array.from({ length: 400 }, (_, i) => 0.1 * 3000 ** (i / 399));
  const gain = frequency.map((w) => 20 * Math.log10((g * Math.hypot(kp, kd * w)) / (w * w + mu)));
  const phase = frequency.map((w) => -180 + (180 / Math.PI) * (Math.atan((kd * w) / kp) - late * w));
  return { frequency, gain, phase };
}

test("margins are where the curves cross their lines", () => {
  const { phase, up } = crossingsOf(rocket(0.8, 0.15, 0.03));
  // By hand: |L| = 1 is a quadratic in w^2.
  const p = 50 - (0.15 * 90) ** 2;
  const w = Math.sqrt(-p / 2 + Math.sqrt(p ** 2 / 4 - 625 + 72 ** 2));
  expect(phase!.frequency).toBeCloseTo(w, 1);
  expect(phase!.phaseDeg + 180).toBeCloseTo((180 / Math.PI) * (Math.atan((0.15 * w) / 0.8) - 0.03 * w), 1);
  expect(phase!.gainDb).toBeCloseTo(0, 6);
  expect(up!.phaseDeg).toBeCloseTo(-180, 6);
  expect(up!.gainDb).toBeLessThan(0);
});

test("an integral adds a limit below, at a low frequency", () => {
  const plain = rocket(0.8, 0.15, 0.03);
  expect(crossingsOf(plain).down).toBeNull(); // it is reached at standstill only
  const phase = plain.phase.map((p, i) => p - (180 / Math.PI) * Math.atan(0.5 / plain.frequency[i]!));
  const { down } = crossingsOf({ ...plain, phase });
  expect(down!.frequency).toBeLessThan(3);
  expect(down!.gainDb).toBeGreaterThan(5);
});

test("a jump of the phase by a whole turn is not a crossing", () => {
  const { up, down } = crossingsOf({ frequency: [1, 2, 3], gain: [-3, -4, -5], phase: [-359, -1, -2] });
  expect([up, down]).toEqual([null, null]);
});
