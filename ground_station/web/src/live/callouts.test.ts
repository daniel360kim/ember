import { expect, test } from "vitest";
import { aState, type StateOverrides } from "../test/state";
import { calloutsBetween, momentOf, remembered, type Moment } from "./callouts";
import type { Liveness } from "./liveness";

const LIVE: Liveness = { state: "live", age: null, stale: false, gone: false };
const board = (over: StateOverrides["board"]): Moment => momentOf(aState({ board: over }), LIVE);

/** What is said along a way, one moment after the other. */
function said(...moments: Moment[]): string[] {
  let before: Moment | null = null;
  return moments.flatMap((now) => {
    const words = calloutsBetween(before, now);
    before = remembered(before, now);
    return words;
  });
}

test("a flight from arming to landing", () => {
  expect(
    said(
      board({ phase: "IDLE" }), board({ phase: "ARMED" }), board({ phase: "BOOST" }), board({ phase: "COAST" }), board({ phase: "APOGEE", highest: 87.6 }),
      board({ phase: "DESCENT", highest: 87.6, deployed: true }), board({ phase: "LANDED", highest: 87.6, deployed: true }),
    ),
  ).toEqual(["Armed", "Launch", "Motor burned out", "Apogee, 88 meters", "Parachute released", "Landed"]);
});

test("nothing is said about what was so from the start, or stays so", () => {
  expect(said(board({ phase: "ARMED", battery: { volts: 7, level: 0.1, state: "low" } }), board({ phase: "ARMED", battery: { volts: 7, level: 0.1, state: "low" } }))).toEqual([]);
});

test("an apogee that was not heard is told with the descent", () => {
  expect(said(board({ phase: "COAST" }), board({ phase: "DESCENT", highest: 1.2 }))).toEqual(["Apogee, 1 meter"]);
});

test("a battery is worth a word when it gets worse", () => {
  const state = (s: "ok" | "low" | "empty" | "none") => board({ battery: { volts: 7, level: 0.1, state: s } });
  expect(said(state("ok"), state("low"), state("empty"), state("low"), state("ok"), state("none"))).toEqual(["Battery low", "Battery empty"]);
});

test("a lost link is called out once, and what was missed when it is back", () => {
  const at = (liveness: Liveness, over: StateOverrides["board"]) => momentOf(aState({ board: over }), liveness);
  const stale = (age: number): Liveness => ({ state: "stale", age, stale: true, gone: false });
  const lost: Liveness = { state: "lost", age: 9, stale: false, gone: true };
  expect(
    said(at(LIVE, { phase: "COAST" }), at(stale(1), { phase: "COAST" }), at(stale(3), { phase: "COAST" }), at(lost, { phase: null }), at(LIVE, { phase: "LANDED" })),
  ).toEqual(["Link lost", "Link back", "Landed"]);
  // A short stutter is not.
  expect(said(at(LIVE, { phase: "COAST" }), at(stale(1), { phase: "COAST" }), at(LIVE, { phase: "COAST" }))).toEqual([]);
});
