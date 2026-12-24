import { expect, test } from "vitest";
import type { FlightRow } from "../../../api/types";
import { releasesOf, summaryOf, verdictOf, worstFirst } from "./releases";

/** Its motor is out 2 s before the top. */
const row = (delay: number | null, speed: number | null, mechanism?: number, outcome = "landed") =>
  ({ outcome, burnout_time: 3.5, apogee_time: 5.5, deployment_delay: delay, deployment_speed: speed, parameters: mechanism === undefined ? {} : { deploy_delay: mechanism } }) as unknown as FlightRow;

const ROWS = [row(0.2, 7), row(0.5, 8, 0.4), row(-0.3, 12, 0.1), row(1.1, 14, 0.2)];

test("the order counts from the top, without the time that the mechanism takes", () => {
  const releases = releasesOf(ROWS, [0, 2]);
  releases.forEach(({ delay }, i) => expect(delay).toBeCloseTo([0.2, 0.1, -0.4, 0.9][i]!));
  expect(releases.map((r) => r.saved)).toEqual([true, false, true, false]);
  const { delay, ...counts } = summaryOf(releases);
  expect(counts).toEqual({ count: 4, never: 0, early: 1, atBurnout: 0, fast: 0, lost: 0, fastest: 14 });
  expect(delay).toEqual({ min: expect.closeTo(-0.4), max: expect.closeTo(0.9) });
});

test("what it means: a parachute that stays in is worse than one that opens hard, and that is worse than an early one", () => {
  const verdict = (...rows: FlightRow[]) => verdictOf(summaryOf(releasesOf(rows, [])));
  expect(verdict(...ROWS)).toMatchObject({ tone: "ok", title: "The parachute opens gently in all 4 flights", text: "At no more than 14 m/s, although the order comes before the top in 1 of them." });
  const early = verdict(...ROWS, row(-1, 20), row(-1.8, 26), row(-1.4, 24, 0.4));
  expect(early).toMatchObject({ tone: "danger", title: "The parachute opens too fast in 3 of 7 flights" });
  expect(early.text).toMatch(/up to 26 m\/s.*In 2 flights .* as soon as the motor is out\./);
  const both = verdict(...ROWS, row(-1.5, 26), row(null, null, undefined, "lost_control"));
  expect(both.title).toBe("The parachute stays stowed in 1 of 6 flights");
  expect(both.text).toContain("In 1 the rocket had fallen over");
});

test("the flights worth a look come first", () => {
  expect(worstFirst(releasesOf([...ROWS, row(null, null)], [])).map((r) => r.n)).toEqual([4, 3, 2, 1, 0]);
});
