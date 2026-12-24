import { expect, test } from "vitest";
import { finenessFor, FrameClock } from "./pace";

const triangles = (count: number, thrift = 0) => {
  const { around, along } = finenessFor(count, thrift);
  return 2 * around * along * count;
};

test("a larger crowd has simpler rockets, and saving makes them simpler still", () => {
  expect(finenessFor(64, 0)).toEqual(finenessFor(1, 0));
  for (const count of [64, 256, 1024]) {
    expect(triangles(count)).toBeLessThan(300_000);
    expect(triangles(count, 1)).toBeLessThan(triangles(count));
  }
  expect(finenessFor(1024, 5)).toEqual(finenessFor(100_000, 0)); // there is an end to it
});

test("tells how fast frames usually come, whatever a few of them did", () => {
  const clock = new FrameClock();
  let now = 0;
  const run = (gaps: number[]) => gaps.map((gap) => clock.tick((now += gap))).find((v) => v !== null) ?? null;
  clock.tick(now);
  expect(run(Array.from({ length: 19 }, () => 16))).toBeNull();
  expect(run([400])).toBe(16);
  // After a pause it begins again, and the pause itself does not count.
  clock.rest();
  now += 10_000;
  clock.tick(now);
  expect(run(Array.from({ length: 20 }, () => 50))).toBe(50);
});
