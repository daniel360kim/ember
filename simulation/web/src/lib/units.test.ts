import { expect, test } from "vitest";
import { displayUnit, parseQuantity, unitLabel } from "./units";

const mm = { unit: "m", display_unit: "mm", display_scale: 1000 };

test("a bare number is in the display unit and is stored in SI", () => {
  expect(parseQuantity("29", mm)).toBe(0.029);
  expect(parseQuantity("29 mm", mm)).toBe(0.029);
  expect(parseQuantity("1,250", mm)).toBe(1.25);
  expect(parseQuantity("-.5e1", mm)).toBe(-0.005);
  expect(parseQuantity("7")).toBe(7);
});

test("other units of the same kind are converted", () => {
  expect(parseQuantity("1.637 in", mm)).toBeCloseTo(0.0415798, 9);
  expect(parseQuantity('2"', mm)).toBeCloseTo(0.0508, 9);
  expect(parseQuantity("1.2m", mm)).toBe(1.2);
  expect(parseQuantity("15 C", { unit: "K" })).toBeCloseTo(288.15, 9);
  expect(parseQuantity("59°F", { unit: "K" })).toBeCloseTo(288.15, 9);
  expect(parseQuantity("1013.25 hPa", { unit: "Pa" })).toBeCloseTo(101325, 6);
  expect(parseQuantity("0.1 rad", { unit: "deg" })).toBeCloseTo(5.729578, 6);
});

test("nonsense and units of another kind are refused", () => {
  for (const text of ["", "abc", "1.2.3", "5 kg", "12 mm extra"]) expect(parseQuantity(text, mm), text).toBeNull();
});

test("labels are typographic", () => {
  expect(unitLabel("kg m^2")).toBe("kg m²");
  expect(unitLabel("m/s^2/rtHz")).toBe("m/s²/√Hz");
  expect(unitLabel("deg")).toBe("°");
  expect(displayUnit(mm)).toEqual({ unit: "mm", scale: 1000 });
  expect(displayUnit({ unit: "s" })).toEqual({ unit: "s", scale: 1 });
});
