// @vitest-environment jsdom
import { act } from "react";
import { beforeEach, expect, test, vi } from "vitest";
import { click, render, type } from "@studio/test/render";
import { ConfirmDialog } from "@studio/ui";
import type { FlightInfo, SdCard } from "@/api/types";
import "@/test/browser";
import { aState, showState } from "@/test/state";
import FlightsPage from ".";
import { Notes } from "./Notes";
import { SdPanel } from "./SdPanel";

const { api } = vi.hoisted(() => ({
  api: { command: vi.fn(), disconnect: vi.fn(), flights: { list: vi.fn(), change: vi.fn(), remove: vi.fn(), add: vi.fn() } },
}));
vi.mock("@/api/client", async (original) => ({ ...(await original<object>()), api }));

const flight = (id: string, over: Partial<FlightInfo> = {}): FlightInfo => ({
  id, name: id, kind: "recording", created: "2026-01-14T10:15:00", size: 50_000, seconds: 40, flew: true, simulated: false, highest: 120, fastest: 38,
  phases: [{ phase: "IDLE", t: 0 }, { phase: "BOOST", t: 10 }], notes: "", problems: [], ...over,
});
const FLIGHTS = [flight("Maiden"), flight("On the bench", { flew: false, phases: [{ phase: "IDLE", t: 0 }] }), flight("Trial", { simulated: true })];
const LOG = { index: 3, name: "flight003.bin", size: 2_000_000, flight: null };
const button = (name: string) => [...document.querySelectorAll("button")].findLast((b) => (b.textContent || b.getAttribute("aria-label"))!.startsWith(name));
const shown = () => [...document.querySelectorAll("tbody a")].map((a) => a.textContent);
const card = (sd: Partial<SdCard>) => act(async () => void showState(aState({ sd })));

beforeEach(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  vi.clearAllMocks();
  location.hash = "#/flights";
  api.command.mockResolvedValue({ ok: true, message: "" });
  api.flights.list.mockResolvedValue(FLIGHTS);
  showState(aState({ recording: null }));
});

test("the list by source and by whether it flew", async () => {
  await render(<FlightsPage />);
  expect(shown()).toEqual(["Maiden", "On the bench", "Trial"]);
  await click(document.querySelector("input[role=switch], [role=switch]")!);
  expect(shown()).toEqual(["Maiden", "Trial"]);
  await click([...document.querySelectorAll("[role=radio]")].find((r) => r.textContent === "Simulated")!);
  expect(shown()).toEqual(["Trial"]);
});

test("a flight is deleted after a question, and the list is read again", async () => {
  await render(<><FlightsPage /><ConfirmDialog /></>);
  await click(document.querySelectorAll("tbody input[type=checkbox]")[0]!);
  await click(button("Delete")!);
  expect(api.flights.remove).not.toHaveBeenCalled();
  api.flights.list.mockResolvedValue(FLIGHTS.slice(1));
  await click(document.querySelector("dialog footer button:last-child")!);
  expect(api.flights.remove.mock.calls).toEqual([["Maiden"]]);
  expect(shown()).toEqual(["On the bench", "Trial"]);
});

test("a list that cannot be read says why, and can be tried again", async () => {
  api.flights.list.mockRejectedValue(new Error("The folder is gone"));
  const { text } = await render(<FlightsPage />);
  expect(text()).toContain("The folder is gone.");
  api.flights.list.mockResolvedValue([]);
  await click(button("Try again")!);
  expect(text()).toContain("No flights yet");
});

test("the card is not read when the station refuses, for its reason", async () => {
  showState(aState({ can: { sd_list: "The board reads its card only while it is not armed." } }));
  const { text } = await render(<SdPanel />);
  expect(text()).toContain("only while it is not armed.");
  expect(button("Read the card")!.disabled).toBe(true);
});

test("a log is downloaded, canceled, tried again after a failure and opened", async () => {
  await render(<SdPanel />);
  await card({ files: [LOG] });
  await click(button("Download")!);
  expect(api.command).toHaveBeenLastCalledWith("sd_download", { index: 3 });

  await card({ files: [LOG], busy: "downloading", transfer: { index: 3, name: LOG.name, received: 500_000, size: LOG.size, rate: 500_000 } });
  expect(document.body.textContent).toContain("3 s left");
  await click(button("Cancel")!);
  expect(api.command).toHaveBeenLastCalledWith("sd_cancel", {});

  await card({ files: [LOG], error: "flight003.bin: parts of it were lost on the way. Try again." });
  expect(document.body.textContent).toContain("parts of it were lost");
  await click(button("Try again")!);
  expect(api.command).toHaveBeenLastCalledWith("sd_download", { index: 3 });

  await card({ files: [{ ...LOG, flight: "2026-01-14_flight003.bin" }] });
  await click(button("Open")!);
  expect(location.hash).toBe("#/flights/2026-01-14_flight003.bin");
});

test("a download that ends with the connection does not end in silence", async () => {
  const { text } = await render(<SdPanel />);
  await card({ files: [LOG], busy: "downloading", transfer: { index: 3, name: LOG.name, received: 0, size: LOG.size, rate: 0 } });
  await card({ files: null });
  expect(text()).toContain("flight003.bin: the connection was lost during the download.");
  await card({ files: [LOG] });
  expect(text()).not.toContain("connection was lost");
});

test("notes save themselves, and say when they could not", async () => {
  vi.useFakeTimers();
  try {
    const saved = vi.fn();
    const { get, text } = await render(<Notes flight={FLIGHTS[0]!} onSaved={saved} />);
    api.flights.change.mockRejectedValueOnce(new Error("The disk is full"));
    await type(get<HTMLTextAreaElement>("textarea"), "C6-5, no wind");
    await act(async () => vi.advanceTimersByTimeAsync(1000));
    expect(text()).toContain("Not saved. The disk is full.");
    api.flights.change.mockResolvedValue(undefined);
    await click(button("Try again")!);
    expect(api.flights.change).toHaveBeenLastCalledWith("Maiden", { notes: "C6-5, no wind" });
    expect(text()).toContain("Saved");
    expect(saved).toHaveBeenCalledTimes(1);
  } finally {
    vi.useRealTimers();
  }
});
