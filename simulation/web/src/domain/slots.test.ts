import { expect, test } from "vitest";
import { SERIES } from "../lib/theme";
import { assignSlots, formatSlots, parseSlots, slotColors } from "./slots";

test("runs keep their colour when another one leaves", () => {
  let slots = assignSlots([], new Set(["a", "b", "c"]))!;
  slots = assignSlots(slots, new Set(["b", "c"]))!;
  expect(slots).toEqual(["", "b", "c"]);
  expect(slotColors(slots).get("b")).toBe(SERIES[1]);
  expect(slotColors(slots, ["red", "blue"])).toEqual(new Map([["b", "blue"]]));
  slots = assignSlots(slots, new Set(["b", "c", "d"]))!;
  expect(slots).toEqual(["d", "b", "c"]);
  expect(assignSlots(slots, new Set(["d"]))).toEqual(["d"]);
  expect(parseSlots(formatSlots(["", "b"]))).toEqual(["", "b"]);
  expect(parseSlots("")).toEqual([]);
});

test("there are only as many as there are colours", () => {
  expect(assignSlots([], new Set("abcdefg"))).toBeNull();
});
