import { expect, test } from "vitest";
import { figureOf, figuresIn, formatFigure } from "./figures";

test("known figures have units, others are guessed from their name", () => {
  expect(formatFigure("apogee", 412.53)).toBe("412.5 m");
  expect(formatFigure("max_tilt", Math.PI / 18)).toBe("10°");
  expect(formatFigure("success_rate", 0.972)).toBe("97.2 %");
  expect(formatFigure("tilt_rms_deg", 1.25)).toBe("1.25°");
  expect(figureOf("tilt_rms_deg").label).toBe("Tilt RMS");
  expect(formatFigure("eval_tilt_p95", 12.45)).toBe("12.45°");
  expect(formatFigure("cost", 0.41234)).toBe("0.4123");
  expect(formatFigure("learning_rate", 0.0003)).toBe("0.0003");
  expect(formatFigure("apogee", null)).toBe("—");
  expect(formatFigure("best", "last_pt")).toBe("Last pt");
  expect([figureOf("deployment_delay").label, formatFigure("deployment_delay", -1.32)]).toEqual(["Opens after apogee", "-1.32 s"]);
});

test("nested parts of a summary are not figures", () => {
  expect(figuresIn({ apogee: 1, statistics: { a: 1 }, list: [1], ok: true, missing: null })).toEqual(["apogee", "ok"]);
});
