import { expect, test } from "vitest";
import { aState } from "./state";

test("a state is whole, and only what is named is different", () => {
  const state = aState({ board: { phase: "ARMED", battery: { state: "low" } }, can: { zero: "Not now" }, checks: { manual: [] } });
  expect(state.board).toEqual({ ...aState().board, phase: "ARMED", battery: { ...aState().board.battery!, state: "low" } });
  expect(state.can).toEqual({ ...aState().can, zero: "Not now" });
  expect(state.checks.manual).toEqual([]);
  expect(aState({ board: { battery: null } }).board.battery).toBeNull();
});
