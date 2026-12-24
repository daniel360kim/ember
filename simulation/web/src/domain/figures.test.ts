import { expect, test } from "vitest";
import { figureOf, figuresIn, formatFigure, resultsOf } from "./figures";

test("known figures have units, others are guessed from their name", () => {
  expect(formatFigure("apogee", 412.53)).toBe("412.5 m");
  expect(formatFigure("max_tilt", Math.PI / 18)).toBe("10°");
  expect(["landing_east", "landing_north", "min_stability", "max_stability"].map((name) => formatFigure(name, -5.427))).toEqual(["-5.427 m", "-5.427 m", "-5.427 cal", "-5.427 cal"]);
  expect([figureOf("landed_rate").label, formatFigure("landed_rate", 0.972)]).toEqual(["Lands safely", "97.2 %"]);
  expect([figureOf("held_within_deg").label, formatFigure("held_within_deg", 45)]).toEqual(["Held within", "45°"]);
  expect(formatFigure("tilt_rms_deg", 1.25)).toBe("1.25°");
  expect(figureOf("tilt_rms_deg").label).toBe("Tilt RMS");
  expect(formatFigure("eval_tilt_p95", 12.45)).toBe("12.45°");
  expect(formatFigure("cost", 0.41234)).toBe("0.4123");
  expect(formatFigure("learning_rate", 0.0003)).toBe("0.0003");
  expect(formatFigure("apogee", null)).toBe("—");
  expect(formatFigure("best", "last_pt")).toBe("Last pt");
  expect([figureOf("deployment_delay").label, formatFigure("deployment_delay", -1.32)]).toEqual(["Opens after apogee", "-1.32 s"]);
});

test("the numbers of a batch are medians with their range, and never those of its nominal flight", () => {
  const spread = { apogee: { p50: 91.94, p5: 74.31, p95: 104.87, mean: 90, std: 11 }, max_tilt: { p50: Math.PI / 60, p5: Math.PI / 90, p95: Math.PI / 18, mean: 1, std: 1 }, burnout_time: { p50: 3.4, p5: 3.4, p95: 3.4 + 1e-12, mean: 3.4, std: 1e-13 } };
  const shown = [
    { key: "flights", label: "Flights", text: "200" }, { key: "apogee", label: "Apogee", text: "91.94 m", range: "74.3 to 105 m" }, { key: "max_tilt", label: "Max tilt", text: "3°", range: "2 to 10°" },
    { key: "burnout_time", label: "Burnout time", text: "3.4 s" },
  ];
  expect(resultsOf({ flights: 200, spread, nominal: { outcome: "landed", apogee: 95.76 } })).toEqual(shown);
  // Older batches hold the numbers of their nominal flight next to the others.
  expect(resultsOf({ flights: 200, success_rate: 1, outcome: "landed", apogee: 95.76, max_tilt: 0.03, spread })).toEqual(shown);
  expect(resultsOf({ outcome: "landed", apogee: 95.76 })).toEqual([{ key: "outcome", label: "Outcome", text: "Landed" }, { key: "apogee", label: "Apogee", text: "95.76 m" }]);
});

test("nested parts of a summary are not figures", () => {
  expect(figuresIn({ apogee: 1, statistics: { a: 1 }, list: [1], ok: true, missing: null })).toEqual(["apogee", "ok"]);
});
