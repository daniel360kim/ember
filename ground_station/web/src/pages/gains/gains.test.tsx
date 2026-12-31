// @vitest-environment jsdom
import { beforeEach, expect, test, vi } from "vitest";
import { drawNothing } from "@studio/test/canvas";
import { click, press, render, type } from "@studio/test/render";
import "@/test/browser";
import { aState, showState, type StateOverrides } from "@/test/state";
import { useEdit } from "./edit";
import GainsPage from "./index";

drawNothing(400, 300);

const FIRST = aState().gains.defaults;
const TUNED = { kp: 1.2, ki: 0.05, kd: 0.3 };
const sent: unknown[] = [];

beforeEach(() => {
  sent.length = 0;
  useEdit.setState({ draft: { x: null, y: null }, linked: null, round: 0 });
  vi.stubGlobal("fetch", async (_url: string, init: RequestInit) => {
    sent.push(JSON.parse(init.body as string));
    return new Response(JSON.stringify({ ok: true, message: "Written" }));
  });
});

async function page(state: StateOverrides = {}) {
  showState(aState(state));
  const view = await render(<GainsPage />);
  const button = (name: string) => [...view.container.querySelectorAll("button")].find((b) => (b.getAttribute("aria-label") ?? b.textContent)!.trim() === name)!;
  const field = (label: string) => view.get<HTMLInputElement>(`input[aria-label="${label}"]`);
  return { ...view, button, field };
}

const DIFFERENT = { gains: { y: TUNED } };

test("only the axis that was changed is written, as a whole", async () => {
  const { button, field } = await page(DIFFERENT);
  expect(button("Write to the board").disabled).toBe(true);
  await type(field("kd of Y"), "0.4");
  await click(button("Write to the board"));
  expect(sent).toEqual([{ name: "write_gains", args: { y: { ...TUNED, kd: 0.4 } } }]);
});

test("axes that are the same change together, until they are told not to", async () => {
  const { button, field, get } = await page();
  await press(field("kp of X"), "ArrowUp");
  expect(field("kp of Y").value).toBe("0.85");
  await click(get('[role="switch"]'));
  await press(field("kp of X"), "ArrowUp", { shiftKey: true });
  expect([field("kp of X").value, field("kp of Y").value]).toEqual(["1.35", "0.85"]);
  await click(button("Revert"));
  expect([field("kp of X").value, field("kp of Y").value]).toEqual(["0.8", "0.8"]);
});

test("a value that cannot be used is not quietly replaced by the last good one", async () => {
  const { button, field, text } = await page(DIFFERENT);
  await type(field("kp of X"), "0.9");
  expect(button("Write to the board").disabled).toBe(false);
  await type(field("kp of X"), "-1");
  expect(button("Write to the board").disabled).toBe(true);
  expect(text()).toContain("It is marked red");
  await click(button("Revert"));
  expect(field("kp of X").value).toBe("0.8");
  expect(text()).not.toContain("It is marked red");
});

test("after the board has forgotten, what it had is one press away, by name", async () => {
  const sets = [{ name: "Windy day", x: TUNED, y: TUNED, saved: "2026-01-14" }];
  const { button, text, rerender } = await page({ gains: { x: TUNED, y: TUNED, sets } });
  expect(text()).not.toContain("has forgotten");
  showState(aState({ gains: { x: FIRST, y: FIRST, forgotten: { x: TUNED, y: TUNED }, sets } }));
  await rerender(<GainsPage />);
  expect(text()).toContain("Before that it had the set “Windy day”");
  await click(button("Write them again"));
  expect(sent).toEqual([{ name: "write_gains", args: { x: TUNED, y: TUNED } }]);
});

test("a set goes into the fields and not to the board", async () => {
  const { button, field } = await page({ gains: { sets: [{ name: "Windy day", x: TUNED, y: FIRST, saved: "2026-01-14" }] } });
  await click(button("Load"));
  expect([field("kp of X").value, field("kp of Y").value]).toEqual(["1.2", "0.8"]);
  expect(sent).toEqual([]);
});

test("the reason of a refusal stands next to the button", async () => {
  const { button, field, text } = await page({ ...DIFFERENT, can: { write_gains: "Gains can only be changed on the ground, before arming." } });
  await type(field("kp of X"), "0.9");
  expect(button("Write to the board").disabled).toBe(true);
  expect(text()).toContain("Gains can only be changed on the ground, before arming.");
});
