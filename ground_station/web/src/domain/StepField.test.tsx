// @vitest-environment jsdom
import { act, useState } from "react";
import { afterEach, expect, test, vi } from "vitest";
import { click, press, render, type } from "@studio/test/render";
import "../test/browser";
import { StepField } from "./StepField";

afterEach(() => void vi.useRealTimers());

async function setup(props: Partial<Parameters<typeof StepField>[0]> = {}, start: number | null = 93.4) {
  const asked = vi.fn();
  function Host() {
    const [value, setValue] = useState(start);
    return <StepField label="Nozzle servo x" value={value} min={45} max={135} {...props} onChange={(v) => (asked(v), setValue(v))} />;
  }
  const view = await render(<Host />);
  const input = view.get<HTMLInputElement>("input");
  return {
    ...view, asked, input,
    note: () => view.get('[role="status"]').textContent,
    button: (label: string) => view.get<HTMLButtonElement>(`button[aria-label="Nozzle servo x: ${label}"]`),
  };
}

const focus = (input: HTMLInputElement) => act(async () => input.focus());
const pointer = (element: Element, what: string) => act(async () => element.dispatchEvent(new MouseEvent(what, { bubbles: true, button: 0 })) as unknown as void);

test("a typed value counts once Enter is pressed", async () => {
  const { input, asked, note } = await setup();
  await focus(input);
  await type(input, "1");
  expect(input.value).toBe("1");
  expect(note()).toBe("Must be at least 45°");
  await type(input, "10");
  await type(input, "101.25");
  expect(input.value).toBe("101.25");
  expect(note()).toBe("Press Enter to use it");
  expect(asked).not.toHaveBeenCalled();
  await press(input, "Enter");
  expect(asked.mock.calls).toEqual([[101.25]]);
  expect(note()).toBe("");
});

test("a value beyond the limit is refused, not changed", async () => {
  const { input, asked, note } = await setup();
  await focus(input);
  await type(input, "200");
  await press(input, "Enter");
  expect(asked).not.toHaveBeenCalled();
  expect(note()).toBe("Must be at most 135°");
  expect(input.value).toBe("200");
  await press(input, "Escape");
  expect(input.value).toBe("93.4");
  // What was not confirmed is dropped when the field is left.
  await type(input, "99");
  await act(async () => input.blur());
  expect(asked).not.toHaveBeenCalled();
  expect((document.querySelector("input") as HTMLInputElement).value).toBe("93.4");
});

test("arrow keys go in steps: middle, coarse with Shift, fine with Alt", async () => {
  const { input, asked } = await setup();
  await focus(input);
  await press(input, "ArrowUp");
  await press(input, "ArrowUp", { shiftKey: true });
  await press(input, "ArrowDown", { altKey: true });
  expect(asked.mock.calls.flat()).toEqual([94.4, 99.4, 99.3]);
  // The number is selected, so that typing starts another one.
  expect([input.selectionStart, input.selectionEnd]).toEqual([0, 4]);
});

test("whole numbers with two steps", async () => {
  const { input, asked, note, container } = await setup({ integer: true, steps: [5, 1] }, 90);
  expect([...container.querySelectorAll("button")].map((b) => b.textContent)).toEqual(["−5", "−1", "+1", "+5"]);
  await focus(input);
  await type(input, "90.5");
  await press(input, "Enter");
  expect(note()).toBe("Must be a whole number");
  await press(input, "Escape");
  await press(input, "ArrowUp", { altKey: true });
  await press(input, "ArrowUp", { shiftKey: true });
  expect(asked.mock.calls.flat()).toEqual([91, 96]);
});

test("a remark stands where the field has nothing to say", async () => {
  const { input, note, get } = await setup({ remark: { text: "No battery", tone: "warn" } });
  expect(note()).toBe("No battery");
  expect(get('[role="status"]').getAttribute("data-tone")).toBe("warn");
  await focus(input);
  await type(input, "100");
  expect(note()).toBe("Press Enter to use it");
});

test("a held button repeats until it is let go or reaches the limit", async () => {
  vi.useFakeTimers();
  const { button, asked, note } = await setup({}, 120);
  await pointer(button("plus 5°"), "pointerdown");
  expect(asked.mock.calls.flat()).toEqual([125]);
  await act(async () => vi.advanceTimersByTime(420));
  expect(asked.mock.calls.flat()).toEqual([125, 130]);
  await act(async () => vi.advanceTimersByTime(1000));
  expect(asked.mock.calls.flat()).toEqual([125, 130, 135]);
  expect(note()).toBe("The limit is 135°");
  await pointer(button("plus 5°"), "pointerup");
  await pointer(button("minus 1°"), "pointerdown");
  await pointer(button("minus 1°"), "pointerup");
  await act(async () => vi.advanceTimersByTime(2000));
  expect(asked.mock.calls.flat()).toEqual([125, 130, 135, 134]);
});

test("quick steps add up even when the outside is slow", async () => {
  const asked = vi.fn();
  const { get } = await render(<StepField label="Angle" value={10} min={0} max={90} onChange={asked} />);
  for (let i = 0; i < 3; i++) await click(get('button[aria-label="Angle: plus 1°"]'));
  expect(asked.mock.calls.flat()).toEqual([11, 12, 13]);
});

test("named positions, an unknown value and a reason not to", async () => {
  const positions = [{ label: "Centre", value: 90 }];
  const { button, asked, get, container } = await setup({ positions }, null);
  expect(button("plus 1°").disabled).toBe(true);
  await click(container.querySelector("button[aria-pressed]")!);
  expect(asked).toHaveBeenCalledWith(90);
  expect(get("button[aria-pressed]").getAttribute("aria-pressed")).toBe("true");
  expect(button("plus 1°").disabled).toBe(false);

  const locked = await setup({ positions, disabled: "Switch the battery on" });
  expect(locked.note()).toBe("Switch the battery on");
  expect(locked.input.disabled).toBe(true);
  expect(locked.container.querySelectorAll("button:not(:disabled)")).toHaveLength(0);
});
