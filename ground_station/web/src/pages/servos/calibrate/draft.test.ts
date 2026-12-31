import { expect, it } from "vitest";
import { aState } from "@/test/state";
import { changes, chuteNumbersOf, isKnown, numbersOf } from "./draft";
import { nozzleSteps, placesFor } from "./plan";

const { j6, chute } = aState().servos;

it("starts from the board, and proposes limits only once something has been measured", () => {
  expect(numbersOf("xy", "j6", j6, {}, 5)).toEqual({ center: 93.4, ratio: 4.2, sign: 1, low: 60, high: 125 });
  expect(numbersOf("xy", "j6", j6, { center: 96 }, 5)).toMatchObject({ center: 96, low: 74, high: 118 });
  expect(numbersOf("xy", "j6", j6, { center: 96, high: 110 }, 5)).toMatchObject({ low: 74, high: 110 });
  expect(numbersOf("xy", "j6", { ...j6, saved: false }, {}, 5)).toMatchObject({ low: 71.4, high: 115.4 });
  // The rotation goes as far as it can, whatever the nozzle needs.
  expect(numbersOf("polar", "j6", { ...j6, saved: false }, { center: 96 }, 7)).toMatchObject({ low: 60, high: 125 });
});

it("does not count on a center once somebody looks for a new one", () => {
  expect(isKnown("center", j6, {})).toBe(true);
  expect(isKnown("center", j6, { trying: 90 })).toBe(false);
  expect(isKnown("center", j6, { trying: 90, center: 92 })).toBe(true);
  expect(isKnown("ratio", { ...j6, saved: false }, {})).toBe(false);
});

it("puts the limits of the parachute servo just outside of what it needs", () => {
  expect(chuteNumbersOf(chute, {})).toEqual({ stowed: 20, released: 110, low: 10, high: 120 });
  expect(chuteNumbersOf(chute, { released: 128 })).toEqual({ stowed: 20, released: 128, low: 17, high: 131 });
});

it("knows what is not on the board yet", () => {
  expect(changes(j6, { center: 93.405, ratio: 4.8, sign: -1, low: 60, high: 125 })).toEqual(["ratio", "sign"]);
});

it("tilts the nozzle of a polar mount while its rotation is calibrated, and keeps the other servo of an X/Y mount in the middle", () => {
  const tilt = { center: 86, ratio: 5, sign: 1 as const, low: 60, high: 105 };
  const turn = { center: 97, ratio: 1, sign: 1 as const, low: 0, high: 180 };
  const along = nozzleSteps("polar").find((s) => s.id === "j6.along")!;
  expect(placesFor(along, "polar", turn, tilt)).toEqual([["j7", 105], ["j6", 97]]);
  const seat = nozzleSteps("polar").find((s) => s.id === "j6.horn")!;
  expect(placesFor(seat, "polar", turn, tilt)).toEqual([["j7", 105], ["j6", 90]]);
  expect(placesFor(seat, "polar", turn, tilt, 94)).toEqual([["j7", 105], ["j6", 94]]);
  const horn = nozzleSteps("xy").find((s) => s.id === "j7.horn")!;
  expect(placesFor(horn, "xy", turn, tilt)).toEqual([["j6", 97], ["j7", 90]]);
  expect(placesFor(nozzleSteps("xy")[0]!, "xy", turn, tilt)).toBeNull();
});
