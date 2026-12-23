import { readFileSync } from "node:fs";
import { expect, test } from "vitest";
import { SERIES, theme, withAlpha } from "./theme";

const css = readFileSync(new URL("../styles/tokens.css", import.meta.url), "utf8");
const token = (name: string) => css.match(new RegExp(`--${name}: (#[0-9A-F]{6});`))?.[1];
const kebab = (name: string) => name.replace(/[A-Z]/g, (c) => `-${c.toLowerCase()}`);

test("canvas colours equal the CSS tokens", () => {
  for (const [name, value] of Object.entries(theme)) expect(token(kebab(name)), name).toBe(value);
  SERIES.forEach((value, i) => expect(token(`series-${i + 1}`)).toBe(value));
});

test("withAlpha appends a two-digit alpha", () => {
  expect(withAlpha("#009FD6", 0.1)).toBe("#009FD61a");
  expect(withAlpha("#009FD6", 0)).toBe("#009FD600");
  expect(withAlpha("#009FD6", 2)).toBe("#009FD6ff");
});
