// @vitest-environment jsdom
import { act } from "react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { click, press, render, type } from "@studio/test/render";
import type { AssistantEvent, AssistantItem, AssistantView } from "../api/types";
import { receive } from "../live/store";
import "../test/browser";
import { aState, showState } from "../test/state";
import { useDraft } from "./Composer";
import { Drawer } from "./Drawer";
import { readable, shortInput } from "./tools";

const sent = vi.fn();
let setup = { ready: true, label: "a-model", problem: null as string | null };
/** What the program answers to a request of the assistant. */
let answer: () => Response;

beforeEach(() => {
  sent.mockReset();
  setup = { ready: true, label: "a-model", problem: null };
  answer = () => new Response(null, { status: 204 });
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
    if (url === "/api/meta") return new Response(JSON.stringify({ assistant: setup }));
    sent(url.replace("/api/assistant", ""), init?.body ? JSON.parse(init.body as string) : undefined);
    return answer();
  });
  useDraft.setState({ text: "" });
  showState(aState());
  receive({ type: "assistant", event: { type: "view", view: { items: [], busy: false, question: null } } });
});
afterEach(() => vi.unstubAllGlobals());

const tell = (event: AssistantEvent) => act(async () => receive({ type: "assistant", event }));
const view = (over: Partial<AssistantView>) => tell({ type: "view", view: { items: [], busy: false, question: null, ...over } });
const user: AssistantItem = { kind: "user", text: "Arm it" };
const button = (name: string, within: ParentNode = document) => [...within.querySelectorAll("button")].find((b) => b.textContent === name)!;

test("Enter sends, Shift+Enter does not, and nothing is sent while it answers", async () => {
  const { get } = await render(<Drawer onClose={() => {}} />);
  const field = get<HTMLTextAreaElement>("textarea");
  await type(field, "Is it ready?");
  await press(field, "Enter", { shiftKey: true });
  expect(sent).not.toHaveBeenCalled();
  await press(field, "Enter");
  expect(sent).toHaveBeenCalledExactlyOnceWith("", { text: "Is it ready?" });
  expect(field.value).toBe("");

  await view({ items: [user], busy: true });
  await type(field, "And now?");
  await press(field, "Enter");
  expect(sent).toHaveBeenCalledTimes(1);
  expect(field.value).toBe("And now?");
  await click(button("Stop"));
  expect(sent).toHaveBeenLastCalledWith("/stop", undefined);
});

test("what could not be sent stays in the field, with the reason", async () => {
  answer = () => new Response(JSON.stringify({ detail: "The assistant is still answering. Stop it first." }), { status: 409 });
  const { get, text } = await render(<Drawer onClose={() => {}} />);
  await type(get<HTMLTextAreaElement>("textarea"), "Hello");
  await press(get("textarea"), "Enter");
  expect(text()).toContain("Stop it first");
  expect(get<HTMLTextAreaElement>("textarea").value).toBe("Hello");
});

test("an answer grows piece by piece, and a failure of a tool shows its reason without unfolding", async () => {
  const { container, get, text } = await render(<Drawer onClose={() => {}} />);
  const failed: AssistantItem = { kind: "tool", name: "set_zero", input: "", output: "Not in flight.", failed: true };
  await view({ items: [user, failed], busy: true });
  await tell({ type: "delta", kind: "assistant", text: "**No**, <b>it" });
  await tell({ type: "delta", kind: "assistant", text: "</b> flies." });
  expect(get("strong").textContent).toBe("No");
  expect(container.querySelector("b")).toBeNull();
  expect(text()).toContain("<b>it</b> flies.");
  expect(get("details + p").textContent).toBe("Not in flight.");
});

test("whoever has scrolled up is left there, until they go to the end or ask something", async () => {
  const { get } = await render(<Drawer onClose={() => {}} />);
  await view({ items: [user], busy: true });
  const log = get("[role=log]");
  Object.defineProperties(log, { scrollHeight: { value: 900 }, clientHeight: { value: 300 } });
  const scrollUp = () => act(async () => {
    log.scrollTop = 100;
    log.dispatchEvent(new Event("scroll"));
  });
  await scrollUp();
  await tell({ type: "delta", kind: "assistant", text: "It is" });
  expect(log.scrollTop).toBe(100);
  await click(button("Follow the answer"));
  expect(log.scrollTop).toBe(900);

  await scrollUp();
  await view({ items: [user, { kind: "assistant", text: "It is" }, user], busy: true });
  expect(log.scrollTop).toBe(900);
  expect(button("Follow the answer")).toBeUndefined();
});

test("a question is answered with one press, and a refusal of the program is shown", async () => {
  const { get, text } = await render(<Drawer onClose={() => {}} />);
  await view({ items: [user], busy: true, question: { id: "7", title: "Write gains for X?", detail: "kp: 0.8 → 0.9", word: null } });
  expect(get("[role=alert]").textContent).toContain("kp: 0.8 → 0.9");
  answer = () => new Response(JSON.stringify({ detail: "This question is no longer open." }), { status: 409 });
  await click(button("Allow"));
  expect(sent).toHaveBeenLastCalledWith("/answer", { id: "7", ok: true });
  expect(text()).toContain("no longer open");
  await click(button("Don't allow"));
  expect(sent).toHaveBeenLastCalledWith("/answer", { id: "7", ok: false });
});

test("a question with a word is only allowed with that word", async () => {
  await render(<Drawer onClose={() => {}} />);
  await view({ items: [user], busy: true, question: { id: "8", title: "Arm the rocket?", detail: "Every check is in order.", word: "ARM" } });
  await click(button("Type ARM to allow"));
  const dialog = document.querySelector("dialog")!;
  const allow = button("Allow", dialog);
  await type(dialog.querySelector("input")!, "arm");
  expect(allow.disabled).toBe(true);
  expect(sent).not.toHaveBeenCalled();
  await type(dialog.querySelector("input")!, "ARM");
  await act(async () => dialog.querySelector("form")!.requestSubmit());
  expect(sent).toHaveBeenCalledExactlyOnceWith("/answer", { id: "8", ok: true, word: "ARM" });
  // It is over when the station says so, also when nobody has answered.
  await click(button("Type ARM to allow"));
  await view({ items: [user] });
  expect(document.querySelector("dialog")).toBeNull();
});

test("without a key it says what is missing and offers no field", async () => {
  setup = { ready: false, label: "", problem: "Set `ANTHROPIC_API_KEY`." };
  const { container, text } = await render(<Drawer onClose={() => {}} />);
  expect(text()).toContain("not set upSet ANTHROPIC_API_KEY.");
  expect(container.querySelector("textarea")).toBeNull();
});

test("tools in words", () => {
  expect(shortInput("part checks")).toBe("checks");
  expect(shortInput("axis x, kp 0.9")).toBe("axis x, kp 0.9");
  expect(readable('{"a":[1]}')).toBe('{\n  "a": [\n    1\n  ]\n}');
  expect(readable("[not] JSON")).toBe("[not] JSON");
});
