import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { LiveConnection, type LinkState } from "./live";
import type { LiveEvent } from "./types";

class FakeSocket {
  static all: FakeSocket[] = [];
  readyState = 0;
  sent: unknown[] = [];
  onopen: (() => void) | null = null;
  onmessage: ((m: { data: string }) => void) | null = null;
  onclose: (() => void) | null = null;
  constructor() {
    FakeSocket.all.push(this);
  }
  send(text: string) {
    this.sent.push(JSON.parse(text));
  }
  open() {
    this.readyState = 1;
    this.onopen?.();
  }
  close() {
    this.readyState = 3;
    this.onclose?.();
  }
}

const last = () => FakeSocket.all.at(-1)!;

let events: LiveEvent[];
let links: LinkState[];
let live: LiveConnection;

beforeEach(() => {
  vi.useFakeTimers();
  FakeSocket.all = [];
  events = [];
  links = [];
  live = new LiveConnection({
    url: "ws://test",
    onEvent: (e) => events.push(e),
    onLink: (s) => links.push(s),
    Socket: FakeSocket as unknown as typeof WebSocket,
  });
  live.start();
});

afterEach(() => {
  live.stop();
  vi.useRealTimers();
});

test("subscribes to watched runs, once per run", () => {
  const leaveA = live.watch("a");
  last().open();
  expect(last().sent).toEqual([{ subscribe: ["a"] }]);
  const leaveSecondA = live.watch("a");
  const leaveB = live.watch("b");
  expect(last().sent.at(-1)).toEqual({ subscribe: ["a", "b"] });
  leaveA();
  leaveA(); // leaving twice counts once
  expect(last().sent).toHaveLength(2);
  leaveSecondA();
  expect(last().sent.at(-1)).toEqual({ subscribe: ["b"] });
  leaveB();
  expect(last().sent.at(-1)).toEqual({ subscribe: [] });
});

test("reconnects with growing delays and subscribes again", () => {
  live.watch("a");
  last().open();
  last().close();
  expect(links.at(-1)).toBe("offline");
  vi.advanceTimersByTime(499);
  expect(FakeSocket.all).toHaveLength(1);
  vi.advanceTimersByTime(1);
  expect(FakeSocket.all).toHaveLength(2);
  last().close(); // refused
  vi.advanceTimersByTime(999);
  expect(FakeSocket.all).toHaveLength(2);
  vi.advanceTimersByTime(1);
  last().open();
  expect(last().sent).toEqual([{ subscribe: ["a"] }]);
  last().close();
  vi.advanceTimersByTime(500); // a successful connection resets the delay
  expect(FakeSocket.all).toHaveLength(4);
});

test("nudge skips the wait, stop ends everything", () => {
  last().open();
  last().close();
  live.nudge();
  expect(FakeSocket.all).toHaveLength(2);
  live.nudge(); // already connecting
  expect(FakeSocket.all).toHaveLength(2);
  live.stop();
  vi.advanceTimersByTime(60_000);
  expect(FakeSocket.all).toHaveLength(2);
});

test("hands parsed events on", () => {
  last().open();
  last().onmessage!({ data: '{"type":"removed","id":"x"}' });
  expect(events).toEqual([{ type: "removed", id: "x" }]);
});
