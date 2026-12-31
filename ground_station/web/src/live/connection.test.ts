import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { LiveConnection } from "./connection";

class FakeSocket {
  static all: FakeSocket[] = [];
  static get last(): FakeSocket {
    return FakeSocket.all.at(-1)!;
  }
  readyState = 0;
  sent: unknown[] = [];
  onopen?: () => void;
  onclose?: () => void;
  onmessage?: (event: { data: unknown }) => void;
  constructor() {
    FakeSocket.all.push(this);
  }
  open() {
    this.readyState = 1;
    this.onopen?.();
  }
  drop() {
    this.readyState = 3;
    this.onclose?.();
  }
  close() {
    this.drop();
  }
  send(text: string) {
    this.sent.push(JSON.parse(text));
  }
}

function connect() {
  const heard = { onEvent: vi.fn(), onRows: vi.fn(), onLink: vi.fn() };
  const connection = new LiveConnection({ url: "ws://here/api/live", ...heard, Socket: FakeSocket as unknown as typeof WebSocket });
  connection.start();
  vi.advanceTimersByTime(0);
  return { connection, ...heard };
}

beforeEach(() => {
  FakeSocket.all = [];
  vi.useFakeTimers();
});
afterEach(() => void vi.useRealTimers());

test("messages go to who they are for", () => {
  const { onEvent, onRows, onLink } = connect();
  FakeSocket.last.open();
  expect(onLink.mock.calls).toEqual([["open"]]);
  FakeSocket.last.onmessage!({ data: '{"type":"session","session":3,"started":""}' });
  expect(onEvent).toHaveBeenCalledWith({ type: "session", session: 3, started: "" });
  const rows = new ArrayBuffer(8);
  FakeSocket.last.onmessage!({ data: rows });
  expect(onRows).toHaveBeenCalledWith(rows);
});

test("it comes back by itself, less and less often while nobody answers", () => {
  const { onLink } = connect();
  FakeSocket.last.open();
  FakeSocket.last.drop();
  expect(onLink).toHaveBeenLastCalledWith("offline");
  for (let i = 0; i < 40; i++) {
    vi.advanceTimersByTime(500);
    if (FakeSocket.last.readyState === 0) FakeSocket.last.drop();
  }
  expect(FakeSocket.all.length).toBeGreaterThan(6);
  expect(FakeSocket.all.length).toBeLessThan(12);
  vi.advanceTimersByTime(3000);
  FakeSocket.last.open();
  expect(onLink).toHaveBeenLastCalledWith("open");
  // It does not say that it is connecting in between: the page would flicker.
  expect(new Set(onLink.mock.calls.flat())).toEqual(new Set(["open", "offline"]));
});

test("raw frames are asked for once however many look at them, and again after a reconnection", () => {
  const { connection } = connect();
  FakeSocket.last.open();
  const [one, two] = [connection.watchFrames(), connection.watchFrames()];
  expect(FakeSocket.last.sent).toEqual([{ frames: true }]);
  FakeSocket.last.drop();
  vi.advanceTimersByTime(500);
  FakeSocket.last.open();
  expect(FakeSocket.last.sent).toEqual([{ frames: true }]);
  one();
  one();
  expect(FakeSocket.last.sent).toHaveLength(1);
  two();
  expect(FakeSocket.last.sent).toEqual([{ frames: true }, { frames: false }]);
});

test("a nudge does not wait, and after stop nothing happens any more", () => {
  const { connection, onLink } = connect();
  FakeSocket.last.drop();
  connection.nudge();
  expect(FakeSocket.all).toHaveLength(2);
  connection.nudge();
  expect(FakeSocket.all).toHaveLength(2);
  connection.stop();
  onLink.mockClear();
  vi.advanceTimersByTime(20_000);
  expect(FakeSocket.all).toHaveLength(2);
  expect(onLink).not.toHaveBeenCalled();
  connection.send({ jog: [1, 2] }); // into nothing, without an error
});
