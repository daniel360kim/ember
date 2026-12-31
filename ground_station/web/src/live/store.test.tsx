// @vitest-environment jsdom
import { act } from "react";
import { beforeEach, expect, test, vi } from "vitest";
import { render } from "@studio/test/render";
import { aState, showState } from "../test/state";
import { sendRows, startSession } from "../test/rows";
import { applyAssistant } from "./assistant";
import { useBoard, useEvents, useNewest, useStateChanges } from "./hooks";
import { livenessOf } from "./liveness";
import { receive, tables, useLiveStore } from "./store";

beforeEach(() => {
  showState(null);
  startSession(1);
});

test("the state is patched by its top-level keys, and what did not change stays the same object", () => {
  receive({ type: "state", state: aState() });
  const before = useLiveStore.getState().state!;
  receive({ type: "state", state: { board: { ...before.board, phase: "ARMED" } } });
  const now = useLiveStore.getState().state!;
  expect(now.board.phase).toBe("ARMED");
  expect(now.servos).toBe(before.servos);
});

test("a new session throws the rows away, and late rows of the old one are not taken", () => {
  sendRows("fast", [{ t: 0, altitude: 5 }, { t: 0.02, altitude: 6 }]);
  sendRows("slow", [{ t: 0, battery: 8 }]);
  expect(tables.fast.length).toBe(2);
  startSession(2);
  expect(tables.fast.length).toBe(0);
  expect(tables.slow.length).toBe(0);
  sendRows("fast", [{ t: 0.04 }], 1);
  expect(tables.fast.length).toBe(0);
  sendRows("fast", [{ t: 0, altitude: 1 }], 2);
  expect(tables.fast.row!.altitude).toBe(1);
});

test("a component renders only when what it reads has changed", async () => {
  receive({ type: "state", state: aState() });
  const renders = vi.fn();
  function Lean() {
    const lean = useBoard((b) => ({ x: Math.round(b.lean![0]), phase: b.phase }));
    renders();
    return <p>{lean ? `${lean.phase} ${lean.x}` : "nothing"}</p>;
  }
  const { text } = await render(<Lean />);
  renders.mockClear();
  const { board } = aState();
  await act(async () => receive({ type: "state", state: { board: { ...board, lean: [0.9, 3], altitude: 7 } } }));
  await act(async () => receive({ type: "state", state: { servos: aState().servos } }));
  expect(renders).not.toHaveBeenCalled();
  await act(async () => receive({ type: "state", state: { board: { ...board, lean: [2.1, 3] } } }));
  expect(renders).toHaveBeenCalledTimes(1);
  expect(text()).toBe("IDLE 2");
});

test("the newest row is read a few times a second, not with every row", async () => {
  vi.useFakeTimers();
  try {
    const renders = vi.fn();
    function Altitude() {
      const altitude = useNewest("fast", (row) => row.altitude);
      renders();
      return <p>{altitude ?? "nothing"}</p>;
    }
    const { text } = await render(<Altitude />);
    expect(text()).toBe("nothing");
    renders.mockClear();
    for (let i = 0; i < 100; i++) {
      await act(async () => {
        sendRows("fast", [{ t: i * 0.02, altitude: i }]);
        vi.advanceTimersByTime(20);
      });
    }
    await act(async () => vi.advanceTimersByTime(200));
    expect(text()).toBe("99");
    expect(renders.mock.calls.length).toBeGreaterThan(15);
    expect(renders.mock.calls.length).toBeLessThan(25);
  } finally {
    vi.useRealTimers();
  }
});

test("events and changes of the state reach those who listen", async () => {
  const changes = vi.fn();
  function Listener() {
    useStateChanges((now, before) => changes(before?.board.phase, now?.board.phase));
    return <p>{useEvents().map((e) => e.text).join(", ")}</p>;
  }
  const { text } = await render(<Listener />);
  await act(async () => {
    receive({ type: "state", state: aState() });
    receive({ type: "events", rows: [{ n: 1, at: "", t: 0, kind: "link", tone: "ok", text: "Connected", detail: "" }] });
  });
  expect(changes).toHaveBeenCalledWith(undefined, "IDLE");
  expect(text()).toBe("Connected");
});

test("how old what is on the screen is", () => {
  const live = { server: "open", link: { status: "live", age: 0.02 }, silence: 0.1, sinceLink: 0.1 } as const;
  expect(livenessOf(live)).toEqual({ state: "live", age: null, stale: false, gone: false });
  // The board is silent: the server says so, and the age goes on in between.
  expect(livenessOf({ ...live, link: { status: "stale", age: 1.2 }, sinceLink: 2 })).toEqual({ state: "stale", age: 3, stale: true, gone: false });
  // The server is silent, although the connection to it is open.
  expect(livenessOf({ ...live, silence: 2.5, sinceLink: 2.5 })).toMatchObject({ state: "stale", stale: true });
  expect(livenessOf({ ...live, link: { status: "lost", age: 4 } })).toMatchObject({ state: "lost", age: 4, gone: true });
  expect(livenessOf({ ...live, link: { status: "closed", age: null } })).toMatchObject({ state: "closed", gone: true });
  expect(livenessOf({ ...live, server: "offline" })).toMatchObject({ state: "off", gone: true });
  expect(livenessOf({ ...live, server: "connecting", link: null })).toMatchObject({ state: "waiting", gone: true });
});

test("what the assistant says grows, and a new kind of text begins a new item", () => {
  let view = applyAssistant({ items: [], busy: false, question: null }, { type: "view", view: { items: [{ kind: "user", text: "Why?" }], busy: true, question: null } });
  view = applyAssistant(view, { type: "delta", kind: "assistant", text: "Beca" });
  view = applyAssistant(view, { type: "delta", kind: "assistant", text: "use." });
  expect(view.items).toEqual([{ kind: "user", text: "Why?" }, { kind: "assistant", text: "Because." }]);
  expect(view.busy).toBe(true);
});
