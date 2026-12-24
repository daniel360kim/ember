import { expect, test } from "vitest";
import type { Policy } from "../../../domain/training";
import { Snapshot } from "../../../state/flights";
import { crowdOf } from "../gym/crowd";
import { isoline, lawAt, pidLaw, readLaw, remarksOn, statesOf } from "./law";

const AXIS = Float32Array.of(-0.2, -0.1, 0, 0.1, 0.2);

/** A controller with other gains at each moment and side: command = kp tilt + kd rate. */
function policyWith(gains: [number, number][][], centre = [0, 0]): Policy {
  const law = ([kp, kd]: [number, number]) => [...AXIS].flatMap((rate) => [...AXIS].map((tilt) => kp * tilt + kd * rate));
  return {
    header: { gains, centre: gains.map(() => centre), arrays: {} } as never,
    arrays: { tilt: AXIS, rate: AXIS, time: Float32Array.from(gains, (_, i) => i), command: Float32Array.from(gains.flat().flatMap(law)), pid: Float32Array.from(law([0.8, 0.15])) },
  };
}

test("reads between the points and between the moments", () => {
  const policy = policyWith([[[1, 0], [2, 0]], [[3, 0], [2, 0.5]]]);
  expect(readLaw(lawAt(policy, 0, 0), 0.05, 0.1)).toBeCloseTo(0.05);
  expect(readLaw(lawAt(policy, 0, 0.5), 0.1, 0)).toBeCloseTo(0.2);
  expect(readLaw(lawAt(policy, 1, 9), 0.1, -0.2)).toBeCloseTo(0.1);
  expect(readLaw(lawAt(policy, 0, 0), 0.3, 0)).toBeNaN();
  expect(readLaw(pidLaw(policy), 0.1, 0.1)).toBeCloseTo(0.095);
});

test("the line where a PD controller does nothing is straight, as steep as the ratio of its gains", () => {
  const pieces = isoline(lawAt(policyWith([[[1, 0.5], [1, 0.5]]]), 0, 0), 0);
  expect(pieces.length).toBeGreaterThan(2);
  for (const [tilt, rate, tilt2, rate2] of pieces) {
    expect(tilt + 0.5 * rate).toBeCloseTo(0, 6);
    expect(tilt2 + 0.5 * rate2).toBeCloseTo(0, 6);
  }
  expect(isoline(lawAt(policyWith([[[1, 0], [1, 0]]]), 0, 0), 5)).toEqual([]);
});

test("remarks: one weak side, gains that follow the burn, and nothing about a policy that is fine", () => {
  const steady = (a: number, b: number): [number, number][][] => Array.from({ length: 5 }, () => [[a, 0.15], [b, 0.15]]);
  expect(remarksOn(policyWith(steady(0.8, 0.82)))).toEqual([]);
  expect(remarksOn(policyWith(steady(0.85, 0.42)))[0]).toMatch(/one side/);
  expect(remarksOn(policyWith([0.6, 0.7, 0.8, 0.9, 1].map((kp): [number, number][] => [[kp, 0.15], [kp, 0.15]])))).toEqual([expect.stringMatching(/harder/)]);
  expect(remarksOn(policyWith(steady(-0.1, 0.4)))).toEqual([expect.stringMatching(/not learned/)]);
  expect(remarksOn(policyWith(steady(0.8, 0.8), [0, -0.04]))).toEqual([expect.stringMatching(/tilt of 2.3°/)]);
});

test("rockets are where they lean and turn, on the side they lean to", () => {
  const time = Float32Array.from({ length: 6 }, (_, k) => 0.02 * k);
  // One leans towards x, which is a turn about y, and falls further. The other leans towards y, a turn about -x, and gets up.
  const about = (axis: number, angle: number) => [0, 1, 2].map((i) => (i === axis ? Math.sin(angle / 2) : 0)).concat(Math.cos(angle / 2));
  const flat = (width: number) => new Float32Array(time.length * 2 * width);
  const crowd = crowdOf(
    new Snapshot({
      header: { arrays: {} } as never,
      arrays: {
        time, position: flat(3), gimbal: flat(2), thrust: flat(1), alive: new Uint8Array(time.length * 2).fill(1), outcome: Uint8Array.of(1, 1),
        quaternion: Float32Array.from([...time].flatMap((t) => [...about(1, 0.05 + 0.5 * t), ...about(0, -(0.1 - 0.2 * t))])),
      },
    }),
  );
  statesOf(crowd, 0, 0.06).forEach((value, i) => expect(value).toBeCloseTo([0.08, 0.5, 0, 0][i]!, 3));
  statesOf(crowd, 1, 0.06).forEach((value, i) => expect(value).toBeCloseTo([0, 0, 0.088, -0.2][i]!, 3));
  expect(statesOf(crowd, 0, 0.06)).toHaveLength(4);
  expect(statesOf(crowd, 0, 0.5)).toEqual([]); // their flights are over
});
