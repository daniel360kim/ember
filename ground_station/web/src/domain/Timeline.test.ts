import { expect, test } from "vitest";
import type { Phase } from "../api/types";
import { stagesOf } from "./Timeline";

const heard = (...phases: [Phase, number][]) => phases.map(([phase, t]) => ({ phase, t }));

test("the timeline tells what is over, what is on and what comes", () => {
  const stages = stagesOf(heard(["IDLE", 0], ["ARMED", 10], ["BOOST", 15], ["COAST", 17]), 20);
  expect(stages.map((s) => s.state)).toEqual(["past", "past", "past", "now", "ahead", "ahead", "ahead"]);
  expect(stages.map((s) => s.seconds)).toEqual([10, 5, 2, 3, null, null, null]);
});

test("a phase that was not heard is skipped, and disarming starts over", () => {
  expect(stagesOf(heard(["IDLE", 0], ["ARMED", 1], ["COAST", 5]), 6).map((s) => s.state)).toEqual(["past", "past", "skipped", "now", "ahead", "ahead", "ahead"]);
  expect(stagesOf(heard(["IDLE", 0], ["ARMED", 1], ["IDLE", 5]), 6).map((s) => s.state)).toEqual(["now", "ahead", "ahead", "ahead", "ahead", "ahead", "ahead"]);
  const recorded = stagesOf(heard(["IDLE", 0], ["ARMED", 1], ["BOOST", 5]), null);
  expect(recorded[2]).toMatchObject({ state: "past", began: 5, seconds: null });
  expect(stagesOf(heard(["IDLE", 0], ["ERROR", 1]), 2).at(-1)).toMatchObject({ phase: "ERROR", state: "now" });
  // The station begins the list anew with the arming, and with a fault.
  expect(stagesOf(heard(["ARMED", 10]), 12).map((s) => s.state).slice(0, 3)).toEqual(["past", "now", "ahead"]);
  expect(stagesOf(heard(["ERROR", 10]), 12).filter((s) => s.state === "ahead")).toHaveLength(7);
  expect(stagesOf([], null).every((s) => s.state === "ahead")).toBe(true);
});
