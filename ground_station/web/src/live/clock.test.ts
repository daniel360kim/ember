import { expect, test } from "vitest";
import { SmoothClock } from "./clock";

/** Samples every 20 ms of data arrive in bunches, and a picture is drawn 60 times a second. */
function play({ bunch, speed = 1, seconds = 6 }: { bunch: number; speed?: number; seconds?: number }) {
  const clock = new SmoothClock();
  const steps: number[] = [];
  const behind: number[] = [];
  let next = 0;
  let newest = 0;
  let last = NaN;
  for (let now = 0; now < seconds * 1000; now += 1000 / 60) {
    while (next <= now) {
      newest = (next / 1000) * speed;
      clock.arrived(newest, next);
      next += bunch;
    }
    const t = clock.at(now);
    if (now > 2000) {
      steps.push(((t - last) * 60) / speed);
      behind.push(newest - t);
    }
    last = t;
  }
  return { steps, behind };
}

test("samples in bunches become an even motion a little behind them", () => {
  const { steps, behind } = play({ bunch: 40 });
  expect(Math.min(...steps)).toBeGreaterThan(0.85);
  expect(Math.max(...steps)).toBeLessThan(1.15);
  expect(Math.min(...behind)).toBeGreaterThanOrEqual(0);
  expect(Math.max(...behind)).toBeLessThan(0.12);
});

test("it never runs past the data, and a longer pause makes it jump", () => {
  const clock = new SmoothClock();
  expect(clock.at(0)).toBeNaN();
  for (let i = 0; i <= 50; i++) {
    clock.arrived(i * 0.02, i * 20);
    clock.at(i * 20);
  }
  for (let now = 1000; now < 3000; now += 16) expect(clock.at(now)).toBeLessThanOrEqual(1);
  expect(clock.at(3000)).toBeCloseTo(1);
  clock.arrived(9, 3010);
  expect(clock.at(3016)).toBeGreaterThan(8.5);
  clock.reset();
  expect(clock.at(3020)).toBeNaN();
});

test("a replay at four times the speed is as even", () => {
  const { steps } = play({ bunch: 40, speed: 4, seconds: 10 });
  expect(Math.min(...steps.slice(-200))).toBeGreaterThan(0.75);
  expect(Math.max(...steps.slice(-200))).toBeLessThan(1.25);
});
