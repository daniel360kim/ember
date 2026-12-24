import { expect, test } from "vitest";
import { placeOf, trackOf, valueAt } from "./gain";

test("a slider moves by ratio around the usual value", () => {
  const track = trackOf(0.8, 0.8, { min: 0 })!;
  expect(track).toMatchObject({ low: 0.1, high: 6.4, zero: true });
  const place = placeOf(0.8, track);
  expect(valueAt(place, track)).toBe(0.8);
  const step = placeOf(1.6, track) - place;
  expect(valueAt(place - step, track)).toBe(0.4);
  expect(valueAt(1, track)).toBe(6.4);
});

test("its left end switches a gain off that may be zero", () => {
  const track = trackOf(0.1, 0, { min: 0 })!;
  expect(placeOf(0, track)).toBe(0);
  expect(valueAt(0, track)).toBe(0);
  expect(valueAt(0.02, track)).toBe(track.low);
  const positive = trackOf(2, 2, { min: 0, minExclusive: true })!;
  expect(valueAt(0, positive)).toBe(0.25);
});

test("it reaches a value that was typed beyond its ends, and stops at what is allowed", () => {
  expect(trackOf(0.8, 20, { min: 0 })).toMatchObject({ low: 0.1, high: 20 });
  expect(trackOf(20, 20, { min: 0, max: 50 })).toMatchObject({ high: 50 });
  const steps = trackOf(25, 25, { min: 2, max: 200, integer: true })!;
  expect(steps).toMatchObject({ low: 3.125, high: 200 });
  expect(Number.isInteger(valueAt(0.4, steps))).toBe(true);
});

test("there is nothing to slide without a value", () => {
  expect(trackOf(0, 0, { min: 0 })).toBeNull();
  expect(trackOf(1, Number.NaN, {})).toBeNull();
});
