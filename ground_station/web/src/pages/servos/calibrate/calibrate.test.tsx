// @vitest-environment jsdom
import "@/test/browser";
import { act } from "react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { click, press, render, type } from "@studio/test/render";
import type { State } from "@/api/types";
import { aState, showState, type StateOverrides } from "@/test/state";
import { Calibrate } from "./Calibrate";
import { useDrafts } from "./draft";

/** A board that does what it is told, and remembers what that was. */
let state: State;
let told: { name: string; args: Record<string, unknown> }[];
let refuse: Record<string, string>;

const show = (next: State) => void (state = showState(next)!);
const board = (overrides: StateOverrides = {}) => show(aState(overrides));
const change = (servos: Partial<State["servos"]>) => show({ ...state, servos: { ...state.servos, ...servos } });

function obey(name: string, args: Record<string, unknown>): void {
  const { servos } = state;
  const servo = args.servo as "j6" | "j7" | "chute";
  if (name === "servo_hold") change({ angle: { ...servos.angle, [servo]: args.angle as number }, held: { ...servos.held, [servo]: true } });
  if (name === "save_servo") change({ [servo]: { ...servos[servo], ...args, saved: true, calibrated: true } });
  if (name === "save_mount") change({ mount: { ...servos.mount, ...args, saved: true } });
  if (name === "steering") change({ steering: args.on as boolean });
  if (name === "chute_unlock") change({ chuteUnlocked: 600 });
}

beforeEach(() => {
  told = [];
  refuse = {};
  useDrafts.setState({ drafts: {} });
  vi.stubGlobal("fetch", async (_url: string, init: RequestInit) => {
    const { name, args } = JSON.parse(init.body as string) as (typeof told)[number];
    told.push({ name, args });
    const reason = refuse[`${name} ${String(args.servo ?? "")}`.trim()];
    if (!reason) obey(name, args);
    return new Response(JSON.stringify({ ok: !reason, message: reason ?? "Done" }));
  });
});
afterEach(() => vi.unstubAllGlobals());

const settle = () => act(async () => new Promise((resolve) => setTimeout(resolve, 10)));

async function open(what: "nozzle" | "chute" = "nozzle") {
  const page = await render(<Calibrate what={what} onClose={() => {}} />);
  const button = (text: string | RegExp) => {
    const found = [...page.container.querySelectorAll("button")].find((b) => (typeof text === "string" ? b.textContent === text : text.test(b.textContent)));
    if (!found) throw new Error(`no button ${text} among ${[...page.container.querySelectorAll("button")].map((b) => b.textContent).join(" | ")}`);
    return found;
  };
  const go = async (text: string | RegExp) => {
    expect(button(text).disabled).toBe(false);
    await click(button(text));
    await settle();
  };
  /** Opens a step from the list. The first of that name, which is the one of the first servo. */
  const step = (title: string) => {
    const found = [...page.container.querySelectorAll<HTMLButtonElement>("nav button")].find((b) => b.querySelector(".truncate")!.textContent === title);
    return { button: found!, open: async () => (await click(found!), settle()) };
  };
  const fill = async (label: string, value: string) => type(page.get<HTMLInputElement>(`input[aria-label="${label}"]`), value);
  const begin = async () => {
    await click(page.get('input[type="checkbox"]'));
    await go(/^Begin$|^Go on/);
  };
  return { ...page, button, go, step, fill, begin };
}

test("begins only when the board knows the mount, the battery is connected and the motor is out", async () => {
  board({ servos: { mount: { saved: false }, powered: false } });
  const { text, button, go, get } = await open();
  expect(text()).toContain("Choose the mount first.");
  await go(/^Polar mount/);
  expect(text()).toContain("Save the mount first.");
  await go(/^Save on the board: Polar/);
  expect(told).toEqual([{ name: "save_mount", args: { kind: "polar", limit: 5, turn: 400 } }]);
  expect(text()).toContain("Connect the battery first.");
  await act(async () => change({ powered: true }));
  expect(button("Begin").disabled).toBe(true);
  await click(get('input[type="checkbox"]'));
  expect(button("Begin").disabled).toBe(false);
});

test("measures the travel, keeps it when somebody leaves and comes back, and saves only at the end", async () => {
  board();
  const first = await open();
  await first.begin();
  await first.step("Travel").open();
  expect(told.at(-1)).toEqual({ name: "servo_hold", args: { servo: "j6", angle: 93.4 } });
  await first.go("109.4°");
  await first.fill("The gauge shows, side 1", "3");
  await first.fill("The gauge shows, side 2", "-3.4");
  first.button("Use 5.00");
  await first.rerender(null);
  await settle();
  expect(told.at(-1)).toEqual({ name: "center", args: {} });

  const again = await open();
  await click(again.get('input[type="checkbox"]'));
  await again.go("Go on: Nozzle X (J6), Travel");
  expect(again.text()).toContain("5.00");
  await again.go("Use 5.00");
  await again.go("Use these limits");
  expect(told.some((c) => c.name === "save_servo")).toBe(false);
  await again.go("Save");
  await again.go("Save on the board");
  expect(told.filter((c) => c.name === "save_servo")).toEqual([{ name: "save_servo", args: { servo: "j6", center: 93.4, ratio: 5, low: 67.4, high: 119.4 } }]);
});

test("takes the center where the servo was put, and says why when it does not go there", async () => {
  board();
  const { begin, go, step, button, text, container } = await open();
  await begin();
  await step("Horn").open();
  await go("The horn is on");
  expect(text()).toContain("not confirmed yet");
  expect(button(/^Save/).disabled).toBe(true);
  const plus = container.querySelector<HTMLButtonElement>('button[aria-label="Nozzle X (J6): plus 5°"]')!;
  await click(plus);
  await settle();
  expect(told.at(-1)).toEqual({ name: "servo_hold", args: { servo: "j6", angle: 95 } });
  refuse["servo_hold j6"] = "The board did not answer.";
  await click(plus);
  await settle();
  expect(text()).toContain("The board did not answer.");
  await go("It is straight");
  expect(step("Straight").button.textContent).toContain("95.0°");
});

test("reverses the tilt of a polar mount before the rotation, and stops steering when the page is left", async () => {
  board({ servos: { mount: { kind: "polar", limit: 7, range: [-90, 90] } }, board: { lean: [10, 0] } });
  const { begin, go, step, text, button, rerender } = await open();
  await begin();
  await step("Steering check").open();
  expect(button("It moves away").disabled).toBe(true);
  await go("Let the nozzle follow the lean");
  await go("It moves the same way");
  expect(text()).toContain("Tilt (J7) turns the wrong way");
  await go("Reverse it and save");
  expect(told.at(-1)).toEqual({ name: "save_servo", args: { servo: "j7", sign: 1 } });
  await go("It moves away");
  expect(button("It moves away").disabled).toBe(true); // now it has to lean along Y
  await act(async () => show({ ...state, board: { ...state.board, lean: [0.5, -9] } }));
  await go("It moves the same way");
  await go("Reverse it and save");
  expect(told.at(-1)).toEqual({ name: "save_servo", args: { servo: "j6", sign: -1 } });
  await rerender(null);
  await settle();
  expect(told.at(-1)).toEqual({ name: "steering", args: { on: false } });
});

test("takes the angle at which the horn of the rotation fits as its zero, and does not move the servo while a key can be in", async () => {
  board({ servos: { mount: { kind: "polar", limit: 5, range: [-90, 90] } } });
  const first = await open();
  await first.begin();
  const horns = () => [...first.container.querySelectorAll<HTMLButtonElement>("nav button")].filter((b) => b.querySelector(".truncate")!.textContent === "Horn");
  await click(horns()[1]!);
  await settle();
  expect(told.at(-1)).toEqual({ name: "servo_hold", args: { servo: "j6", angle: 90 } });
  await click(first.get('button[aria-label="Rotation (J6): plus 5°"]'));
  await settle();
  expect(told.at(-1)).toEqual({ name: "servo_hold", args: { servo: "j6", angle: 95 } });
  const before = told.length;
  await first.go("The horn is on, the key is out");
  expect(first.text()).toContain("Set the zero of the rotation");
  expect(told.length).toBe(before);
  await first.go("This is the zero");
  expect(first.step("Zero").button.textContent).toContain("95.0°");

  await click(horns()[1]!);
  await settle();
  const still = told.length;
  await first.rerender(null);
  await settle();
  expect(told.length).toBe(still);
});

test("swaps the numbers together with the plugs", async () => {
  board({ board: { lean: [10, 0] } });
  const { begin, go, step } = await open();
  await begin();
  await step("Steering check").open();
  await go("Let the nozzle follow the lean");
  await go("It moves sideways");
  await go("I have swapped them");
  await go("Save on the board");
  expect(told.filter((c) => c.name === "save_servo").map((c) => c.args)).toEqual([
    { servo: "j6", center: 88.1, ratio: 4.2, low: 60, high: 120 },
    { servo: "j7", center: 93.4, ratio: 4.2, low: 60, high: 125 },
  ]);
});

test("moves the parachute servo only after DEPLOY has been typed, and locks it when the page is left", async () => {
  board();
  const { begin, go, button, get, text, rerender } = await open("chute");
  await click(get('input[type="checkbox"]'));
  expect(button("Begin").disabled).toBe(true);
  await go("Unlock the servo");
  await type(get<HTMLInputElement>("dialog input"), "deploy");
  expect(get<HTMLButtonElement>('dialog button[type="submit"]').disabled).toBe(true);
  await type(get<HTMLInputElement>("dialog input"), "DEPLOY");
  await act(async () => get<HTMLFormElement>("dialog form").requestSubmit());
  await settle();
  await click(get('input[type="checkbox"]'));
  await begin();
  await go(/^Keep 20/);
  const angle = get<HTMLInputElement>('input[aria-label="Parachute servo"]');
  await type(angle, "98.5");
  await press(angle, "Enter");
  await settle();
  await go(/^It lets go here/);
  expect(text()).toContain("108.5°");
  await go("Use 108.5°");
  await go("Save on the board");
  expect(told.slice(-2)).toEqual([
    { name: "save_servo", args: { servo: "chute", stowed: 20, released: 108.5, low: 17, high: 111.5 } },
    { name: "chute_stow", args: {} },
  ]);
  await rerender(null);
  await settle();
  expect(told.at(-1)).toEqual({ name: "chute_lock", args: {} });
});
