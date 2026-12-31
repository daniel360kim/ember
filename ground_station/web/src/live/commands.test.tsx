// @vitest-environment jsdom
import { act } from "react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { click, render } from "@studio/test/render";
import type { CommandResult } from "../api/types";
import { aState, showState } from "../test/state";
import { CommandButton, run, useRefusal } from "./commands";
import { useLiveStore } from "./store";

let answer: (result: CommandResult) => void;
const fetched = vi.fn();

beforeEach(() => {
  fetched.mockReset();
  vi.stubGlobal("fetch", (url: string, init: RequestInit) => {
    fetched(url, JSON.parse(init.body as string));
    return new Promise((resolve) => (answer = (result) => resolve(new Response(JSON.stringify(result)))));
  });
  showState(aState());
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

test("a command that fails on the way comes back as a refusal with a sentence", async () => {
  vi.stubGlobal("fetch", async () => Promise.reject(new TypeError("Failed to fetch")));
  expect(await run("zero")).toEqual({ ok: false, message: "The ground station program is not running" });
});

test("the button runs the command and says what came of it, for a while", async () => {
  vi.useFakeTimers();
  const { get, text } = await render(<CommandButton name="zero" args={{ a: 1 }} explain>Set zero here</CommandButton>);
  await click(get("button"));
  await click(get("button")); // impatient
  expect(fetched.mock.calls).toEqual([["/api/command", { name: "zero", args: { a: 1 } }]]);
  expect(get("button").hasAttribute("aria-busy")).toBe(false);
  await act(async () => vi.advanceTimersByTime(300));
  expect(get("button").getAttribute("aria-busy")).toBe("true");
  await act(async () => answer({ ok: true, message: "Zero is set" }));
  expect(get("button").hasAttribute("aria-busy")).toBe(false);
  expect(get('[role="status"]').textContent).toBe("Zero is set");
  await act(async () => vi.advanceTimersByTime(7000));
  expect(text()).toBe("Set zero here");
});

test("what would be refused is disabled, with the reason next to it or as a tooltip", async () => {
  showState(aState({ can: { zero: "Only on the ground and disarmed" } }));
  const { get, rerender, text } = await render(<CommandButton name="zero" explain>Set zero here</CommandButton>);
  expect(get<HTMLButtonElement>("button").disabled).toBe(true);
  expect(get('[role="status"]').textContent).toBe("Only on the ground and disarmed");
  expect(get("button").getAttribute("aria-describedby")).toBe(get('[role="status"]').id);

  await rerender(<CommandButton name="zero">Set zero here</CommandButton>);
  expect(text()).not.toContain("Only on the ground");
  expect(get("[data-tip]").getAttribute("data-tip")).toBe("Only on the ground and disarmed");

  await rerender(<CommandButton name="center" unless="Nothing has changed" explain>Centre</CommandButton>);
  expect(get('[role="status"]').textContent).toBe("Nothing has changed");
});

test("without the program nothing can be done", async () => {
  function Refusal() {
    return <p>{useRefusal("disarm") ?? "allowed"}</p>;
  }
  const { text } = await render(<Refusal />);
  expect(text()).toBe("allowed");
  await act(async () => useLiveStore.setState({ server: "offline" }));
  expect(text()).toBe("The ground station program is not running");
});
