// @vitest-environment jsdom
import { act } from "react";
import { beforeEach, expect, test, vi } from "vitest";
import { click, press, render, type } from "@studio/test/render";
import type { CommandResult } from "../api/types";
import "../test/browser";
import { aState, showState } from "../test/state";
import { ArmButton, notReadyFrom } from "./ArmButton";
import { ConfirmWord } from "./ConfirmWord";

const dialog = () => document.querySelector("dialog");
const field = () => dialog()!.querySelector("input")!;
const submit = () => dialog()!.querySelector<HTMLButtonElement>('button[type="submit"]')!;
/** What the browser does with Enter in a form: nothing when its button is disabled. */
const enter = async () => {
  await press(field(), "Enter");
  if (!submit().disabled) await act(async () => dialog()!.querySelector("form")!.requestSubmit());
};

beforeEach(() => void showState(aState()));

async function ask(onConfirm = vi.fn(async (_word: string): Promise<CommandResult> => ({ ok: true, message: "Armed" }))) {
  const onClose = vi.fn();
  const dialogWith = (pointless: string | null) => (
    <ConfirmWord title="Arm the rocket" word="ARM" action="Arm" notReady={[{ id: "a", title: "Area clear" }]} pointless={pointless} onConfirm={onConfirm} onClose={onClose} />
  );
  const { rerender } = await render(dialogWith(null));
  return { onConfirm, onClose, now: (pointless: string | null) => rerender(dialogWith(pointless)) };
}

test("Enter does nothing before the word is right, and does not cancel", async () => {
  const { onConfirm, onClose } = await ask();
  expect(dialog()!.textContent).toContain("Area clear");
  await enter();
  await type(field(), "arm");
  await enter();
  expect(dialog()!.textContent).toContain("In capital letters");
  expect(submit().disabled).toBe(true);
  expect(onConfirm).not.toHaveBeenCalled();
  expect(onClose).not.toHaveBeenCalled();

  await type(field(), "ARM");
  await enter();
  expect(onConfirm).toHaveBeenCalledWith("ARM");
  expect(onClose).toHaveBeenCalledTimes(1);
});

test("a refusal stays in the dialog, and one can try again", async () => {
  const answers: CommandResult[] = [{ ok: false, message: "The rocket is not upright" }, { ok: true, message: "Armed" }];
  const { onClose } = await ask(vi.fn(async () => answers.shift()!));
  await type(field(), "ARM");
  await enter();
  expect(dialog()!.querySelector('[role="status"]')!.textContent).toBe("The rocket is not upright");
  expect(onClose).not.toHaveBeenCalled();
  await enter();
  expect(onClose).toHaveBeenCalledTimes(1);
});

test("it closes by itself once the question has become pointless", async () => {
  const { onClose, now } = await ask();
  await now("Only on the ground and disarmed");
  expect(onClose).toHaveBeenCalledTimes(1);
});

test("arming asks first, shows what is not ready and sends the word", async () => {
  const sent = vi.fn();
  vi.stubGlobal("fetch", async (_url: string, init: RequestInit) => (sent(JSON.parse(init.body as string)), new Response(JSON.stringify({ ok: true, message: "Armed" }))));
  const { get } = await render(<ArmButton />);
  await click(get("button"));
  expect(sent).not.toHaveBeenCalled();
  expect(dialog()!.textContent).toContain("Not ticked");
  await type(field(), "ARM");
  await enter();
  expect(sent).toHaveBeenCalledWith({ name: "arm", args: { confirm: "ARM" } });
  expect(dialog()).toBeNull();
  vi.unstubAllGlobals();
});

test("what speaks against arming, the worst first", () => {
  const { checks } = aState();
  const auto = checks.auto.map((c, i) => ({ ...c, status: (["warn", "fail", "ok", "unknown"] as const)[i]! }));
  expect(notReadyFrom({ auto, manual: checks.manual }).map((n) => [n.title, n.tone])).toEqual([
    ["Sensors", "danger"], ["Battery", "warn"], ["Upright", "warn"], ["Area clear", "warn"],
  ]);
  expect(notReadyFrom({ auto: checks.auto, manual: [] })).toEqual([]);
});
