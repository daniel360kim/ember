// @vitest-environment jsdom
import { act } from "react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { render } from "../test/render";
import { tip, TooltipHost } from "./Tooltip";

beforeEach(() => void vi.useFakeTimers());
afterEach(() => void vi.useRealTimers());

const page = (text: string | undefined) => (
  <>
    <button {...tip(text)}>Go</button>
    <TooltipHost />
  </>
);
const bubble = () => document.querySelector("[role=tooltip]")?.textContent ?? null;

test("shows up when the pointer rests, and follows what there is to say", async () => {
  const view = await render(page("Nothing to do yet"));
  await act(async () => view.get("button").dispatchEvent(new Event("pointerover", { bubbles: true })) as unknown as void);
  expect(bubble()).toBeNull();
  await act(async () => vi.advanceTimersByTime(500) as unknown as void);
  expect(bubble()).toBe("Nothing to do yet");
  expect(view.get("button").getAttribute("aria-describedby")).toBe("tooltip");
  await view.rerender(page("Starts it"));
  expect(bubble()).toBe("Starts it");
  await view.rerender(page(undefined));
  expect(bubble()).toBeNull();
  expect(view.get("button").hasAttribute("aria-describedby")).toBe(false);
});

test("goes away with the pointer", async () => {
  const view = await render(page("Hello"));
  await act(async () => view.get("button").dispatchEvent(new Event("pointerover", { bubbles: true })) as unknown as void);
  await act(async () => vi.advanceTimersByTime(500) as unknown as void);
  await act(async () => document.body.dispatchEvent(new Event("pointerover", { bubbles: true })) as unknown as void);
  expect(bubble()).toBeNull();
});
