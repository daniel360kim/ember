import { expect, test } from "vitest";
import { decimalsFor, fieldLabel, formatAgo, formatDuration, formatFixed, formatNumber, formatQuantity, humanize, sentence } from "./format";

test("formatNumber keeps the integer part and significant figures", () => {
  expect(formatNumber(12345.6)).toBe("12,346");
  expect(formatNumber(1.23456)).toBe("1.235");
  expect(formatNumber(0.0012345)).toBe("0.001235");
  expect(formatNumber(0.00001234)).toBe("1.23e-5");
  expect(formatNumber(3.2e9)).toBe("3.20e9");
  expect(formatNumber(-0)).toBe("0");
  expect(formatNumber(null)).toBe("—");
  expect(formatNumber(NaN)).toBe("—");
});

test("formatFixed has no negative zero", () => {
  expect(formatFixed(-0.004, 2)).toBe("0.00");
  expect(formatFixed(-0.006, 2)).toBe("-0.01");
});

test("quantities use the display unit", () => {
  expect(formatQuantity(0.0415, { unit: "m", display_unit: "mm", display_scale: 1000 })).toBe("41.5 mm");
  expect(formatQuantity(5, { unit: "deg" })).toBe("5°");
  expect(formatQuantity(undefined, { unit: "s" })).toBe("—");
});

test("durations and ages", () => {
  expect(formatDuration(3.24)).toBe("3.2 s");
  expect(formatDuration(185)).toBe("3 min 05 s");
  expect(formatDuration(8040)).toBe("2 h 14 min");
  const now = Date.parse("2026-05-01T12:00:00Z");
  expect(formatAgo("2026-05-01T11:59:50Z", now)).toBe("just now");
  expect(formatAgo("2026-05-01T11:48:00Z", now)).toBe("12 min ago");
  expect(formatAgo("2026-05-01T09:00:00Z", now)).toBe("3 h ago");
});

test("messages of the server become sentences, with fields in words and names as they are", () => {
  expect(sentence("throat_diameter is too small, set unit_scale")).toBe("Throat diameter is too small, set unit scale");
  expect(sentence("'left_fin' is not in cad/my_rocket.step")).toBe("'left_fin' is not in cad/my_rocket.step");
  expect(sentence("bad.eng, line 1: no header")).toBe("bad.eng, line 1: no header");
  expect(sentence("g++ failed: src/main.cpp:22: error: ‘g_policy’ was not declared")).toBe("g++ failed: src/main.cpp:22: error: ‘g_policy’ was not declared");
});

test("humanize knows our abbreviations and leaves other text alone", () => {
  expect(humanize("cg_override")).toBe("CG override");
  expect(humanize("rail_exit_speed")).toBe("Rail exit speed");
  expect(humanize("su2_3d")).toBe("SU2 3D");
  expect(humanize("printed_fdm")).toBe("Printed FDM");
  expect(humanize("+x")).toBe("+x");
  expect(humanize("Estes F15")).toBe("Estes F15");
});

test("labels drop the unit the value already shows", () => {
  expect(fieldLabel("limit_deg", "deg")).toBe("Limit");
  expect(fieldLabel("rate_limit_deg_s", "deg/s")).toBe("Rate limit");
  expect(fieldLabel("integral_max_deg_s", "deg s")).toBe("Integral max");
  expect(fieldLabel("filter_hz", "Hz")).toBe("Filter");
  expect(fieldLabel("mass_override", "kg")).toBe("Mass override");
  expect(fieldLabel("limit_deg")).toBe("Limit deg");
});

test("numbers of a column share their decimals", () => {
  const column = (values: (number | null)[]) => values.map((v) => formatFixed(v, decimalsFor(values)));
  expect(column([1.6, 2.758, 5])).toEqual(["1.60", "2.76", "5.00"]);
  expect(column([17.3, 5.94, null])).toEqual(["17.3", "5.9", "—"]);
  expect(column([1234, 5.5])).toEqual(["1234", "6"]);
  expect(column([0.0312, 0.2])).toEqual(["0.031", "0.200"]);
  expect(column([0, 0])).toEqual(["0", "0"]);
});
