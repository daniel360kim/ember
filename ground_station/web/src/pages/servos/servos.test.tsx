// @vitest-environment jsdom
import { act } from "react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { click, press, render, type } from "@studio/test/render";
import type { CommandResult } from "@/api/types";
import "@/test/browser";
import { aState, showState, type StateOverrides } from "@/test/state";
import ServosPage from ".";

let answer: CommandResult;
let sent: { name: string; args: Record<string, unknown> }[];

beforeEach(() => {
  answer = { ok: true, message: "Done" };
  sent = [];
  location.hash = "#/servos";
  vi.stubGlobal("fetch", async (_url: string, init: RequestInit) => {
    sent.push(JSON.parse(init.body as string));
    return new Response(JSON.stringify(answer));
  });
});
afterEach(() => void vi.unstubAllGlobals());

async function open(overrides: StateOverrides = {}) {
  showState(aState(overrides));
  const page = await render(<ServosPage />);
  const card = (servo: string) => page.get(`[data-servo="${servo}"]`);
  const button = (text: string, within: Element = page.container) => {
    const found = [...within.querySelectorAll("button")].find((b) => b.textContent === text || b.getAttribute("aria-label") === text);
    if (!found) throw new Error(`no button "${text}"`);
    return found;
  };
  return { ...page, card, button, angle: (servo: string) => card(servo).querySelector<HTMLInputElement>("[data-angle] input")! };
}

const change = (overrides: StateOverrides) => act(async () => void showState(aState(overrides)));
const focus = (input: HTMLInputElement) => act(async () => input.focus());

test("an angle, a limit where the servo stands, and saving it, all with the keyboard", async () => {
  const { angle, card, button } = await open();
  await focus(angle("j6"));
  await type(angle("j6"), "70");
  await press(angle("j6"), "Enter");
  await press(angle("j6"), "ArrowDown");
  expect(sent).toEqual([{ name: "servo_hold", args: { servo: "j6", angle: 70 } }, { name: "servo_hold", args: { servo: "j6", angle: 69 } }]);
  // The telemetry still says the old angle; what was asked for counts.
  await press(angle("j6"), "l");
  expect(card("j6").textContent).toContain("Not saved yet");
  await press(angle("j6"), "s", { ctrlKey: true });
  expect(sent.at(-1)).toEqual({ name: "save_servo", args: { servo: "j6", low: 69 } });
  await change({ servos: { j6: { low: 69 }, angle: { j6: 69 } } });
  expect(card("j6").textContent).not.toContain("Not saved yet");
  expect(button("Save", card("j6")).disabled).toBe(true);

  await press(angle("j6"), "PageDown");
  expect(document.activeElement).toBe(angle("j7"));
});

test("what the board refuses stands next to Save, and the edit is not lost", async () => {
  const { card, button } = await open({ servos: { angle: { j7: 61 } } });
  answer = { ok: false, message: "The limits have to be at least 10° apart." };
  await click(button("Upper: set here", card("j7")));
  await click(button("Save", card("j7")));
  expect(sent.at(-1)!.args).toEqual({ servo: "j7", high: 61 });
  expect(card("j7").textContent).toContain("at least 10° apart");
  expect(card("j7").textContent).toContain("Not saved yet");
  expect(card("j7").textContent).toContain("lies outside the limits");
  await click(button("Undo", card("j7")));
  expect(card("j7").textContent).not.toContain("Not saved yet");
});

test("the parachute servo moves only after the word", async () => {
  const { angle, card, button, container } = await open();
  expect(angle("chute").disabled).toBe(true);
  await click(button("Unlock"));
  const word = container.querySelector<HTMLInputElement>("dialog input")!;
  // Keys of the card are letters of the word: none may be taken away from it.
  const key = new KeyboardEvent("keydown", { key: "L", bubbles: true, cancelable: true });
  await act(async () => void word.dispatchEvent(key));
  expect(key.defaultPrevented).toBe(false);
  await type(word, "DEPLOY");
  await act(async () => container.querySelector("dialog form")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })) as unknown as void);
  expect(sent).toEqual([{ name: "chute_unlock", args: { confirm: "DEPLOY" } }]);
  await change({ servos: { chuteUnlocked: 582 } });
  expect(angle("chute").disabled).toBe(false);
  expect(card("chute").textContent).toContain("Lock 9:42");
});

test("a parachute servo that is not stowed stands out, but not after a flight", async () => {
  const { card } = await open({ servos: { chuteOpen: true } });
  expect(card("chute").hasAttribute("data-alarm")).toBe(true);
  expect(card("chute").textContent).toContain("does not hold the parachute");
  await change({ servos: { chuteOpen: true }, board: { phase: "DESCENT" } });
  expect(card("chute").hasAttribute("data-alarm")).toBe(false);
});

test("a board that has not been told its mount asks for it", async () => {
  const { text, get, button } = await open({ servos: { mount: { saved: false } } });
  expect(text()).toContain("the board assumes X/Y");
  await click(get('[data-kind="polar"]'));
  expect(text()).toContain("steers later than X/Y");
  await click([...get('[aria-label="Nozzle mount"]').querySelectorAll("button")].find((b) => b.textContent === "Save")!);
  expect(sent).toEqual([{ name: "save_mount", args: { kind: "polar", limit: 5, turn: 400 } }]);
  await change({ servos: { mount: { kind: "polar", limit: 5, saved: true, range: [-90, 90] } } });
  expect(text()).not.toContain("assumes");
  expect(text()).toContain("Turns the plane in which the nozzle tilts");
  expect(button("Change").disabled).toBe(false);
});

test("direction and tilt of a polar mount are sent as x and y", async () => {
  const { button, get } = await open({ servos: { mount: { kind: "polar", limit: 7, range: [-90, 90] } } });
  await click(button("Direction and tilt"));
  const field = (name: string) => get<HTMLInputElement>(`[role="group"][aria-label="${name}"] input`);
  await focus(field("Direction"));
  await type(field("Direction"), "90");
  await press(field("Direction"), "Enter");
  await focus(field("Tilt"));
  await type(field("Tilt"), "3");
  await press(field("Tilt"), "Enter");
  expect(sent.map((s) => s.args)).toEqual([{ x: 0, y: 0 }, { x: 0, y: -3 }]);
});

test("the steering check names the side to which the nozzle has to point, and ends with the page", async () => {
  const { text, rerender } = await open({ servos: { steering: true }, board: { lean: [0.4, 9] } });
  expect(text()).toContain("It leans towards +Y, by 9.0°. The end of the real nozzle has to point towards −Y.");
  await rerender(null);
  expect(sent).toEqual([{ name: "steering", args: { on: false } }]);
});

test("the released firmware: whole degrees between 60 and 120, and nothing that it cannot keep", async () => {
  const { text, angle, card, button, container } = await open({ servos: { known: "assumed", storable: false, step: 1, mount: { saved: false }, angle: { j6: 90 }, j6: { center: 90, low: 30, high: 150, saved: false } } });
  expect(text()).toContain("released firmware");
  expect(text()).not.toContain("Tell the board");
  expect([...container.querySelectorAll("button")].some((b) => b.textContent === "Change")).toBe(false);
  await focus(angle("j6"));
  for (const [typed, problem] of [["90.5", "Must be a whole number"], ["121", "Must be at most 120°"]] as const) {
    await type(angle("j6"), typed);
    expect(card("j6").textContent).toContain(problem);
  }
  await click(button("Edit numbers", card("j6")));
  expect(button("Center: set here", card("j6")).disabled).toBe(true);
});

test("without a battery it says that nothing moves", async () => {
  const { text } = await open({ servos: { powered: false } });
  expect(text()).toContain("No battery: numbers change here, but no servo moves.");
  expect(text()).toContain("No battery: the number changes, the servo does not move");
});
