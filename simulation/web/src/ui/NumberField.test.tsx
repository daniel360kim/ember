// @vitest-environment jsdom
import { act, useState } from "react";
import { expect, test, vi } from "vitest";
import { press, render, type } from "../test/render";
import { nudge, numberText, rangeProblem, stepFor } from "./number";
import { NumberField, type NumberFieldProps } from "./NumberField";

const mm = { unit: "m", display_unit: "mm", display_scale: 1000 };

test("steps follow the size of the value", () => {
  expect(stepFor(50)).toBe(1);
  expect(stepFor(0.8)).toBeCloseTo(0.01);
  expect(stepFor(1500)).toBe(100);
  expect(stepFor(3, { integer: true })).toBe(1);
  expect(stepFor(512, { integer: true })).toBe(10);
  expect(stepFor(0, { min: 0, max: 1 })).toBeCloseTo(0.01);
});

test("nudging respects bounds", () => {
  expect(nudge(0.05, 1, 1, {}, mm)).toBe(0.051);
  expect(nudge(0.001, -5, 1, { min: 0 }, mm)).toBe(0);
  expect(nudge(0.001, -5, 1, { min: 0, minExclusive: true }, mm)).toBe(0.001);
  expect(nudge(11, 5, 1, { max: 12, integer: true }, {})).toBe(12);
});

test("texts and range messages are in the display unit", () => {
  expect(numberText(0.0415798, mm, 6)).toBe("41.5798");
  expect(numberText(1234567, {}, 6)).toBe("1234567");
  expect(numberText(3.5e-5, {}, 6)).toBe("3.5e-5");
  expect(numberText(0.1 + 0.2, {}, 12)).toBe("0.3");
  expect(rangeProblem(0, { min: 0, minExclusive: true }, mm)).toBe("Must be more than 0 mm");
  expect(rangeProblem(50, { max: 45 }, { unit: "deg" })).toBe("Must be at most 45°");
  expect(rangeProblem(1.5, { integer: true })).toBe("Must be a whole number");
  expect(rangeProblem(1, { min: 0, max: 1 })).toBeNull();
});

function setup(props: Partial<NumberFieldProps> = {}) {
  const changes = vi.fn();
  let outside: (v: number | null) => void = () => {};
  function Host() {
    const [value, setValue] = useState<number | null>(props.value ?? 0.05);
    outside = setValue;
    return (
      <NumberField
        meta={mm}
        {...props}
        value={value}
        onChange={(v) => {
          changes(v);
          setValue(v);
        }}
      />
    );
  }
  return { changes, view: render(<Host />), set: (v: number) => act(async () => outside(v)) };
}

test("typing reports SI values and keeps the text", async () => {
  const { changes, view } = setup();
  const input = (await view).get<HTMLInputElement>("input");
  expect(input.value).toBe("50");
  await type(input, "2.");
  await type(input, "2.5");
  expect(input.value).toBe("2.5");
  expect(changes.mock.calls).toEqual([[0.002], [0.0025]]);
  await type(input, "1 in");
  expect(changes).toHaveBeenLastCalledWith(0.0254);
});

test("values out of range stay in the field, are explained and not reported", async () => {
  const { changes, view } = setup({ min: 0, minExclusive: true });
  const { get } = await view;
  await act(async () => get("input").focus());
  await type(get("input"), "-4");
  expect(changes).not.toHaveBeenCalled();
  expect(get<HTMLInputElement>("input").value).toBe("-4");
  expect(get("[role=alert]").textContent).toBe("Must be more than 0 mm");
  await press(get("input"), "Escape");
  expect(get<HTMLInputElement>("input").value).toBe("50");
});

test("an empty field is null only where that is allowed", async () => {
  const strict = setup();
  await type((await strict.view).get("input"), "");
  expect(strict.changes).not.toHaveBeenCalled();
  const loose = setup({ nullable: true });
  await type((await loose.view).get("input"), "");
  expect(loose.changes).toHaveBeenCalledWith(null);
});

test("arrow keys step, and a change from outside wins over the text", async () => {
  const { changes, view, set } = setup();
  const input = (await view).get<HTMLInputElement>("input");
  await act(async () => input.focus());
  await press(input, "ArrowUp");
  expect(changes).toHaveBeenLastCalledWith(0.051);
  await press(input, "ArrowDown", { shiftKey: true });
  expect(changes).toHaveBeenLastCalledWith(0.041);
  await type(input, "7");
  await set(0.09); // undo, for example
  expect(input.value).toBe("90");
});
