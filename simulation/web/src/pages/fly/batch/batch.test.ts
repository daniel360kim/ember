import { expect, test } from "vitest";
import type { Dispersion } from "../../../api/specs";
import type { FlightRow, ParameterInfo } from "../../../api/types";
import { bandsOf, deviationsOf, ellipseOutline, failuresFirst, parameterName, percentile, questionsOf, ringsFor } from "./batch";

const row = (outcome: FlightRow["outcome"]): FlightRow => ({ outcome, parameters: {} });

test("failures come first, each group as it was flown", () => {
  const flights = failuresFirst([row("landed"), row("lost_control"), row("landed"), row("ballistic")], [0, 1, 3]);
  expect(flights.map((f) => f.n)).toEqual([1, 3, 0, 2]);
  expect(flights.map((f) => f.saved)).toEqual([true, true, true, false]);
});

test("percentiles lie between the ranks", () => {
  expect(percentile([1, 2, 3, 4], 50)).toBe(2.5);
  expect(percentile([7], 95)).toBe(7);
  expect(percentile([0, 10], 5)).toBeCloseTo(0.5);
});

test("bands leave out flights that were only saved because they failed", () => {
  // Three flights in a row and a later one that failed, at two instants. One had ended before the second.
  const values = [1, 2, 3, NaN, 5, 6, 100, 100];
  const bands = bandsOf(values, [0, 1, 2, 9], 2);
  expect(bands.count).toBe(3);
  expect([...bands.middle]).toEqual([3, 4]);
  expect([...bands.nominal]).toEqual([1, 2]);
  expect([...bandsOf([], [], 0).middle]).toEqual([]);
});

test("landing ellipses point where the compass says", () => {
  const outline = ellipseOutline({ sigma: 1, probability: 0.39, semi_major: 10, semi_minor: 2, azimuth_deg: 90 }, [5, 7], 4);
  const [end, side] = [outline[0]!, outline[1]!];
  expect(end[0]).toBeCloseTo(15); // the long axis points east
  expect(end[1]).toBeCloseTo(7);
  expect(side[0]).toBeCloseTo(5);
  expect(Math.abs(side[1] - 7)).toBeCloseTo(2);
});

test("rings have round distances and are few", () => {
  expect(ringsFor(217)).toEqual([50, 100, 150, 200]);
  expect(ringsFor(8)).toEqual([2, 4, 6, 8]);
  expect(ringsFor(743)).toEqual([200, 400, 600]);
});

test("the question about success comes first when flights failed", () => {
  expect(questionsOf({ apogee: [], success: [], max_tilt: [], odd: [] }).map((q) => q.value)).toEqual(["success", "max_tilt", "apogee", "odd"]);
});

test("parameters and their components have names", () => {
  expect(parameterName("wind_offset", 0)).toBe("Extra wind, east");
  expect(parameterName("cg_offset", 1)).toBe("CG offset, y");
  expect(parameterName("thrust_misalign", "magnitude")).toBe("Thrust misalignment, size");
  expect(parameterName("thrust_scale", null)).toBe("Thrust");
});

test("the most unusual parameters of a flight come first, by how close to its limit each was", () => {
  const info = (name: string, unit = ""): ParameterInfo => ({ name, unit, size: 1, doc: "", nominal: 1, group: "", spread: null });
  const spread: Record<string, Dispersion> = {
    thrust_scale: { distribution: "uniform", low: 0.9, high: 1.1 },
    wind_offset: { distribution: "uniform", low: [-2, -2, 0], high: [2, 2, 0] },
    ca_scale: { distribution: "fixed", low: 1, high: null },
    gust_seed: { distribution: "uniform", low: 0, high: 1000 },
  };
  const found = deviationsOf({ thrust_scale: 1.05, wind_offset: [0.2, -1.9, 0], ca_scale: 1, gust_seed: 990 }, [info("thrust_scale"), info("wind_offset", "m/s"), info("ca_scale"), info("gust_seed")], spread);
  expect(found.map((d) => d.name)).toEqual(["Extra wind, north", "Thrust"]);
  expect(found[0]!.position).toBeCloseTo(-0.95);
  expect(found[0]!.text).toBe("-1.9 m/s");
});
