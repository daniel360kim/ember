// @vitest-environment jsdom
import { beforeEach, expect, test, vi } from "vitest";
import { click, press, render, type } from "@studio/test/render";
import type { TestInfo } from "@/api/types";
import "@/test/browser";
import { aState, showState, type StateOverrides } from "@/test/state";
import { Editor } from "./Checklist";
import PreflightPage from "./index";

const sent: { url: string; body: unknown }[] = [];
let answer = { ok: true, message: "Running" };

beforeEach(() => {
  sent.length = 0;
  answer = { ok: true, message: "Running" };
  vi.stubGlobal("fetch", async (url: string, init: RequestInit) => {
    sent.push({ url, body: JSON.parse(init.body as string) });
    return new Response(JSON.stringify(answer));
  });
});

const list = aState().tests.list;
const having = (id: number, changes: Partial<TestInfo>) => ({ tests: { list: list.map((t) => (t.id === id ? { ...t, ...changes } : t)) } });

async function page(state: StateOverrides = {}) {
  showState(aState(state));
  const view = await render(<PreflightPage />);
  const button = (name: string) => {
    const found = [...view.container.querySelectorAll("button")].find((b) => (b.getAttribute("aria-label") ?? b.textContent)!.trim() === name);
    if (!found) throw new Error(`no button "${name}"`);
    return found;
  };
  return { ...view, button };
}

test("Run all leaves out what moves or sounds", async () => {
  const { button } = await page();
  await click(button("Run all"));
  expect(sent.map((s) => s.body)).toEqual([{ name: "run_tests", args: { ids: [0, 1, 2, 4] } }]);
});

test("something that moves starts only after a warning, on a second press", async () => {
  const { button, text } = await page();
  await click(button("Run: Nozzle sweep"));
  expect(sent).toEqual([]);
  expect(text()).toContain("Keep fingers and cables away");
  await click(button("Move the nozzle"));
  expect(sent.map((s) => s.body)).toEqual([{ name: "run_tests", args: { ids: [8] } }]);
  expect(text()).not.toContain("Keep fingers and cables away");
});

test("the board passes an actuator without knowing, so the person is asked", async () => {
  const { button, text } = await page(having(9, { verdict: "pass", detail: "3 chirps" }));
  expect(text()).toContain("Did you hear three chirps?");
  expect(text()).toContain("0 of 6 passed");
  await click(button("No"));
  expect(sent.map((s) => s.body)).toEqual([{ name: "test_seen", args: { id: 9, seen: false } }]);
});

test("a failure shows the answer of the board and what to do, without hovering", async () => {
  const { text } = await page(having(0, { verdict: "fail", detail: "out of range / dead", help: "Check the solder joints." }));
  expect(text()).toContain("out of range / dead");
  expect(text()).toContain("Check the solder joints.");
});

test("in ERROR the reason comes first, and is not repeated among the checks", async () => {
  const problem = { title: "The barometer does not answer", detail: "Check the solder joints of the barometer." };
  const { container, text } = await page({ board: { phase: "ERROR", problem }, can: { arm: "It cannot be armed." } });
  expect(container.querySelector('[role="alert"] h2')!.textContent).toBe(problem.title);
  expect(text().split(problem.detail)).toHaveLength(2);
  expect(text()).toContain("It cannot be armed.");
});

test("ticking an item of the own list", async () => {
  const { get } = await page();
  await click(get('input[aria-label="Area clear"]'));
  expect(sent).toEqual([{ url: "/api/checklist/b", body: { done: true } }]);
});

test("the list is renamed, sorted and added to in place, and saved as a whole", async () => {
  const onClose = vi.fn();
  const { get } = await render(<Editor items={["Motor in", "Area clear"]} onClose={onClose} />);
  await type(get<HTMLTextAreaElement>('[aria-label="Item 1"]'), "Motor and igniter in");
  await press(get('[aria-label="Item 1"]'), "ArrowDown", { altKey: true });
  // What was typed and not added counts too: it is easily forgotten.
  await type(get<HTMLTextAreaElement>('[aria-label="New item"]'), "Camera running");
  await press(get('[aria-label="Item 1"]'), "Enter");
  expect(sent).toEqual([{ url: "/api/checklist", body: { items: ["Area clear", "Motor and igniter in", "Camera running"] } }]);
  expect(onClose).toHaveBeenCalled();
});
