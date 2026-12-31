// @vitest-environment jsdom
import { act } from "react";
import { beforeEach, expect, test, vi } from "vitest";
import { click, render, type } from "@studio/test/render";
import type { EventRow, FrameRow } from "@/api/types";
import { events as eventLog, frames as frameLog, receive } from "@/live/store";
import "@/test/browser";
import { aState, showState } from "@/test/state";
import { growth, NO_DAMAGE, withSample } from "./damage";
import { eventMatcher, eventsAsCsv, eventsAsText, NO_FILTER } from "./events";
import { anatomy, isPeriodic, messageMatcher } from "./messages";
import LinkPage from ".";

const AT = "2026-01-14T10:15:00.250";
const event = (n: number, over: Partial<EventRow> = {}): EventRow => ({ n, at: AT, t: 12.34, kind: "command", tone: "ok", text: `Event ${n}`, detail: "", ...over });
const frame = (n: number, type: string, text = "", direction: FrameRow["direction"] = "in"): FrameRow => ({ n, at: AT, direction, type, text, hex: "eb 90 00 40 02 12 34" });

beforeEach(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  location.hash = "#/link";
  eventLog.clear();
  frameLog.clear();
  showState(aState());
});

/** The logs are read five times a second. */
const settle = () => act(async () => new Promise<void>((resolve) => setTimeout(resolve, 230)));
const button = (name: string) => [...document.querySelectorAll("button")].find((b) => b.textContent?.startsWith(name))!;

test("events by kind, text and problems", () => {
  const refused = event(1, { tone: "danger", text: "Arm: refused", detail: "The parachute servo is not stowed" });
  const armed = event(2, { kind: "phase", tone: "warn", text: "Armed" });
  const low = event(3, { kind: "alert", tone: "warn", text: "Battery low" });
  const found = (filter: Partial<typeof NO_FILTER>) => [refused, armed, low].filter(eventMatcher({ ...NO_FILTER, ...filter })).map((e) => e.n);
  expect(found({})).toEqual([1, 2, 3]);
  expect(found({ kinds: new Set(["phase", "alert"]) })).toEqual([2, 3]);
  expect(found({ problems: true })).toEqual([1, 3]); // being armed is none
  expect(found({ text: "STOWED arm" })).toEqual([1]);
});

test("events as a file", () => {
  const rows = [event(1, { tone: "danger", text: 'Say "no"', detail: "=1+1" }), event(2, { t: null })];
  expect(eventsAsText(rows).split("\n")[0]).toBe('2026-01-14 10:15:00.250     12.3 s  Command     ! Say "no": =1+1');
  expect(eventsAsCsv(rows).split("\r\n").slice(1, 3)).toEqual([`${AT},12.34,command,danger,"Say ""no"""," =1+1"`, `${AT},,command,ok,"Event 2",""`]);
});

test("what is telemetry and what is not", () => {
  const all = [frame(1, "TELEM_FAST"), frame(2, "CMD_PING", "–", "out"), frame(3, "ACK", "PING: OK"), frame(4, "CMD_ARM", "", "out"), frame(5, "ACK", "ARM: BAD_STATE")];
  expect(all.filter((f) => !isPeriodic(f)).map((f) => f.n)).toEqual([4, 5]);
  expect(all.filter(messageMatcher("commands", "in")).map((f) => f.n)).toEqual([5]);
  expect(all.filter(messageMatcher("ACK", "both")).map((f) => f.n)).toEqual([3, 5]);
});

test("the bytes of a message", () => {
  expect(anatomy("eb 90 02 40 02 21 00 12 34").map((b) => [b.name, b.hex])).toEqual([
    ["Start", "eb 90"], ["Length", "02"], ["Type", "40"], ["Version", "02"], ["Contents", "21 00"], ["Checksum", "12 34"],
  ]);
  expect(anatomy("eb 90 00 20 02 12 34").map((b) => b.name)).not.toContain("Contents");
});

test("damage counts for a minute, and from the beginning with another connection", () => {
  let samples = withSample([], { ...NO_DAMAGE, crc: 5 }, 0);
  expect(growth(samples)).toEqual(NO_DAMAGE);
  samples = withSample(withSample(samples, { ...NO_DAMAGE, crc: 7 }, 1000), { ...NO_DAMAGE, crc: 7 }, 30_000);
  expect(growth(samples).crc).toBe(2);
  expect(growth(withSample(samples, { ...NO_DAMAGE, crc: 7 }, 62_000)).crc).toBe(0);
  expect(growth(withSample(samples, { ...NO_DAMAGE, crc: 1 }, 62_000)).crc).toBe(1);
});

test("the log stands still while it is held, and goes on where it is", async () => {
  receive({ type: "events", rows: [event(1), event(2, { tone: "danger", text: "Arm: refused", detail: "The whole reason." })] });
  const { get, container } = await render(<LinkPage />);
  expect(get("[role=log]").textContent).toContain("The whole reason.");
  const first = () => container.querySelector("article")!.textContent;
  expect(first()).toContain("Arm: refused"); // the newest first
  await click(button("Hold"));
  await act(async () => receive({ type: "events", rows: [event(3), event(4)] }));
  await settle();
  expect(first()).toContain("Arm: refused");
  expect(button("Show the newest").textContent).toContain("2");
  await click(button("Show the newest"));
  expect(first()).toContain("Event 4");
  await type(get<HTMLInputElement>("input[aria-label='Find in the events']"), "reason");
  expect(container.querySelectorAll("article").length).toBe(1);
});

test("commands and answers outlive the telemetry around them", async () => {
  location.hash = "#/link?tab=messages";
  const { container, text } = await render(<LinkPage />);
  await act(async () => receive({ type: "frames", rows: [frame(1, "CMD_ARM", "with its magic number", "out"), frame(2, "ACK", "ARM: BAD_STATE")] }));
  await settle();
  await act(async () => receive({ type: "frames", rows: Array.from({ length: 5100 }, (_, i) => frame(3 + i, "TELEM_FAST")) }));
  await settle();
  expect(frameLog.rows[0]!.n).toBeGreaterThan(2);
  expect(container.querySelectorAll("tbody tr").length).toBe(2);
  expect(text()).toContain("ARM: BAD_STATE");
  await click(container.querySelector("tbody tr")!);
  expect(text()).toContain("The answer to every command");
});
