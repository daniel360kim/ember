import { expect, test } from "vitest";
import { summaryOf } from "./summary";

const columns: Record<string, number[]> = {
  //         pad   up             top  down          on the ground, and still
  t: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
  altitude: [0, 0, 20, 50, 60, NaN, 30, 8, 2.1, 2.3, 2, 2],
  climb: [0, 0, 30, 20, 0, NaN, -15, -12, 0, 0, 0, 0],
  tilt: [1, 1, 4, 6, 8, NaN, 60, 80, 90, 90, 90, 90],
};
const rows = { length: 12, column: (name: string) => columns[name] ?? null };
const UP = [{ phase: "ARMED", t: 0 }, { phase: "BOOST", t: 1 }, { phase: "COAST", t: 2 }, { phase: "DESCENT", t: 4 }] as const;

test("the time in the air ends with the last movement and not with the notice of the board", () => {
  expect(summaryOf(rows, [...UP, { phase: "LANDED", t: 11 }])).toEqual({ air: 6, fastest: 30, tilt: 6 });
});

test("without a launch or a landing there is nothing to sum up", () => {
  expect(summaryOf(rows, [...UP])).toBeNull();
  expect(summaryOf(rows, [{ phase: "LANDED", t: 11 }])).toBeNull();
});
