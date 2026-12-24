import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { Playback } from "./playback";

let frames: ((now: number) => void)[] = [];
let now = 0;

function advance(seconds: number) {
  now += seconds * 1000;
  frames.splice(0).forEach((f) => f(now));
}

beforeEach(() => {
  frames = [];
  now = 0;
  vi.spyOn(performance, "now").mockImplementation(() => now);
  vi.stubGlobal("requestAnimationFrame", (f: (now: number) => void) => frames.push(f));
  vi.stubGlobal("cancelAnimationFrame", () => (frames = []));
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

test("runs at its speed, stops at the end and starts over from there", () => {
  const playback = new Playback(0, 1);
  const times: number[] = [];
  playback.onTime((t) => times.push(t));
  playback.setSpeed(2);
  playback.play();
  advance(0.05);
  expect(playback.time).toBeCloseTo(0.1);
  for (let i = 0; i < 12; i++) advance(0.05);
  expect(playback.time).toBe(1);
  expect(playback.playing).toBe(false);
  expect(times.at(-1)).toBe(1);
  playback.play();
  expect(playback.time).toBe(0);
});

test("does not jump after the tab was hidden", () => {
  const playback = new Playback(0, 100);
  playback.play();
  advance(30);
  expect(playback.time).toBeCloseTo(0.1);
});

test("does not run backwards when the first frame began before it was started", () => {
  const playback = new Playback(0, 100);
  now = 20;
  playback.play();
  advance(-0.008);
  expect(playback.time).toBe(0);
  advance(0.05);
  expect(playback.time).toBeCloseTo(0.05);
});

test("loops when asked to, and stays inside the range", () => {
  const playback = new Playback(0, 1);
  playback.setLoop(true);
  playback.seek(5);
  expect(playback.time).toBe(1);
  playback.seek(0.98);
  playback.play();
  advance(0.05);
  expect(playback.time).toBe(0);
  expect(playback.playing).toBe(true);
  playback.setRange(0.5, 2);
  expect(playback.time).toBe(0.5);
  playback.pause();
  expect(frames).toHaveLength(0);
});

test("an empty range does not play", () => {
  const playback = new Playback();
  playback.play();
  expect(playback.playing).toBe(false);
});

test("keeps the pace it is offered until somebody chooses a speed", () => {
  const playback = new Playback(0, 10);
  playback.setPace((t) => (t < 1 ? 0.5 : 10));
  playback.play();
  advance(0.1);
  expect(playback.time).toBeCloseTo(0.05);
  playback.seek(2);
  advance(0.1);
  expect(playback.time).toBeCloseTo(3);
  playback.setSpeed(1);
  playback.setPace(() => 5); // of another flight
  advance(0.1);
  expect(playback.time).toBeCloseTo(3.1);
  playback.setSpeed("auto");
  playback.setPace(null);
  advance(0.1);
  expect(playback.time).toBeCloseTo(3.2);
  playback.pause();
});
