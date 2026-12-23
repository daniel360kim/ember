import { expect, test } from "vitest";
import { COLORMAPS, colormap, fitScale, parseHex, scaleColor, toOklab } from "./color";
import { theme } from "./theme";

const lab = (name: (typeof COLORMAPS)[number], i: number) => toOklab(colormap(name).at(i / 255));

test.each(COLORMAPS)("%s changes evenly from end to end", (name) => {
  const steps = Array.from({ length: 51 }, (_, k) => {
    const [a, b] = [lab(name, k * 5), lab(name, Math.min(255, k * 5 + 5))];
    return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  });
  const mean = steps.reduce((s, v) => s + v, 0) / steps.length;
  for (const step of steps) expect(Math.abs(step / mean - 1)).toBeLessThan(0.3);
});

test.each(["sequential", "thermal"] as const)("%s gets lighter all the way, so it survives greyscale", (name) => {
  for (let i = 0; i < 250; i += 5) expect(lab(name, i + 5)[0]).toBeGreaterThan(lab(name, i)[0]);
});

test("every colour stands out from the background", () => {
  const background = toOklab(parseHex(theme.bg));
  for (const name of COLORMAPS) for (let i = 0; i < 256; i += 15) expect(lab(name, i)[0] - background[0]).toBeGreaterThan(0.15);
});

test("the middle of the diverging map is neutral and its ends weigh the same", () => {
  const [, a, b] = lab("diverging", 127);
  expect(Math.hypot(a, b)).toBeLessThan(0.04);
  expect(Math.abs(lab("diverging", 0)[0] - lab("diverging", 255)[0])).toBeLessThan(0.05);
});

test("scales cover the data", () => {
  expect(fitScale([3, NaN, 7])).toEqual({ map: "sequential", min: 3, max: 7 });
  expect(fitScale([-1, 4], "diverging")).toEqual({ map: "diverging", min: -4, max: 4 });
  expect(fitScale([2, 2])).toEqual({ map: "sequential", min: 2, max: 3 });
  expect(fitScale([])).toEqual({ map: "sequential", min: 0, max: 1 });
  expect(scaleColor({ map: "thermal", min: 0, max: 10 }, 99)).toEqual(colormap("thermal").at(1));
});
