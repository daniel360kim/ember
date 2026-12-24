import { expect, test } from "vitest";
import type { CalibratedChannel, Calibration, Estimate } from "../calibration";
import { figuresOf, heightText } from "./figures";

const scale = { name: "barometer scale", unit: "x", usual: 1, spread: 0.04, value: 0.977, deviation: 0.024, interval: [0.93, 1.02], learned: 0.6 } satisfies Estimate;
const channel = { name: "altitude", label: "Altitude", unit: "m", display_unit: "", display_scale: 1, misfit: { fitted: { before: 47, after: 0.4 } } } as CalibratedChannel;

const result = (apogee: Calibration["apogee"], more: Partial<Calibration> = {}): Calibration => ({ apogee, instruments: [scale], channels: [channel], window: [0, 9.9], horizon: 9.9, ...more }) as Calibration;
const ROCKET = { recorded: 577.5, before: 661, after: 577.9, flown: 591.8 };

test("the height of the rocket is told from what its altimeter shows", () => {
  const shown = figuresOf(result(ROCKET)).map(({ label, value, beside }) => [label, value, beside]);
  expect(shown).toEqual([["Apogee, recorded", "577.5", ""], ["Apogee, calibrated", "577.9", "was 661"], ["Rocket itself", "592", "± 15"], ["Altitude off by", "0.40", "was 47"]]);
  expect(heightText(result(ROCKET))).toBe("The calibrated rocket itself gets to 592 ± 15 m: by this fit the barometer shows 2.3 % too little.");
  expect(heightText(result({ ...ROCKET, flown: 578.2 }))).toBe("");
  const high = result({ recorded: 5231, before: 4840, after: 5234, flown: 5357.2 }, { instruments: [{ ...scale, deviation: 0.007 }] });
  expect(figuresOf(high).slice(0, 3).map(({ value, beside }) => [value, beside])).toEqual([["5,231", ""], ["5,234", "was 4,840"], ["5,357", "± 38"]]);
});

test("a part of a log foretells the rest, and the whole of it only repeats itself", () => {
  const foretold = { ...ROCKET, low: 573.7, expected: 578.9, high: 581.4 };
  const [recorded, expected] = figuresOf(result(foretold, { window: [0, 5] }));
  expect(recorded).toMatchObject({ value: "577.5", beside: "" });
  expect(expected).toMatchObject({
    label: "Apogee, foretold", value: "578.9", beside: "574–581",
    hint: "What the log until 5 s lets expect of the instrument. Nine out of ten flights that fit it, with their gusts and small errors, get to between 573.7 and 581.4 m. This is their median.",
  });
  // Older results have such a range in any case, and do not say how high the rocket itself was.
  const { flown: _, ...older } = foretold;
  const texts = figuresOf(result(older));
  expect(texts.map((f) => f.label)).toEqual(["Apogee, recorded", "Apogee, calibrated", "Altitude off by"]);
});
