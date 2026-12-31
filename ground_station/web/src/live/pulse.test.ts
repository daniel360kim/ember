// @vitest-environment jsdom
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { Pulse, throttled } from "./pulse";

beforeEach(() => void vi.useFakeTimers());
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

test("a pulse is as fast as asked for, starts at once and does not miss the last change", () => {
  const pulse = new Pulse();
  const [slow, fast] = [vi.fn(), vi.fn()];
  const stop = pulse.at(10)(slow);
  pulse.at(50)(fast);
  expect(pulse.at(10)).toBe(pulse.at(10)); // or React would subscribe with every render
  for (let ms = 0; ms < 1000; ms += 5) {
    pulse.changed();
    vi.advanceTimersByTime(5);
  }
  expect(slow.mock.calls.length).toBeGreaterThanOrEqual(10);
  expect(slow.mock.calls.length).toBeLessThanOrEqual(11);
  expect(fast.mock.calls.length).toBeGreaterThan(45);
  pulse.changed();
  slow.mockClear();
  vi.advanceTimersByTime(100);
  expect(slow).toHaveBeenCalledTimes(1);
  stop();
  pulse.changed();
  vi.advanceTimersByTime(1000);
  expect(slow).toHaveBeenCalledTimes(1);
});

test("nothing is drawn while the page is hidden, and at once when it comes back", () => {
  const pulse = new Pulse();
  const draw = vi.fn();
  pulse.at(10)(draw);
  const visibility = vi.spyOn(document, "visibilityState", "get").mockReturnValue("hidden");
  for (let i = 0; i < 20; i++) {
    pulse.changed();
    vi.advanceTimersByTime(100);
  }
  expect(draw).not.toHaveBeenCalled();
  visibility.mockReturnValue("visible");
  document.dispatchEvent(new Event("visibilitychange"));
  expect(draw).toHaveBeenCalledTimes(1);
});

test("a throttled call sends the first value at once and always the last one", () => {
  const sent: number[] = [];
  const send = throttled((v: number) => sent.push(v), 40);
  for (let i = 0; i <= 100; i++) {
    send(i);
    vi.advanceTimersByTime(4);
  }
  vi.advanceTimersByTime(100);
  expect(sent[0]).toBe(0);
  expect(sent.at(-1)).toBe(100);
  expect(sent.length).toBeLessThanOrEqual(12);
});
