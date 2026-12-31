// @vitest-environment jsdom
import { act } from "react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { drawNothing } from "@studio/test/canvas";
import { click, press, render, type } from "@studio/test/render";
import { Dialog, TextField } from "@studio/ui";
import type { Alert } from "../api/types";
import { refreshLiveness } from "../live/liveness";
import { useLiveStore } from "../live/store";
import "../test/browser";
import { aState, showState, type StateOverrides } from "../test/state";
import { Alerts, byUrgency } from "./Alerts";
import { App } from "./App";
import { ConnectionMenu } from "./ConnectionMenu";
import { Disarm } from "./Disarm";
import { ErrorBoundary } from "./ErrorBoundary";
import { linkAlert } from "./link";
import { NothingConnected } from "./NothingConnected";
import { inOrder } from "./ports";
import { href, parseRoute } from "./router";
import { SourceBand } from "./SourceBand";
import { TopBar } from "./TopBar";

const fetched = vi.fn();
const PORTS = [
  { device: "COM1", name: "Communications port", board: false },
  { device: "COM5", name: "Teensy 4.1 flight computer", board: true },
];

const NO_LINK = { link: { status: "closed", source: null, label: "", port: null } } as const;

beforeEach(() => {
  drawNothing(400, 300);
  fetched.mockReset();
  vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
    fetched(`${init?.method} ${url}`, init?.body ? JSON.parse(init.body as string) : undefined);
    return new Response(JSON.stringify(url === "/api/ports" ? PORTS : { ok: true, message: "Done" }));
  });
});
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const show = (over?: StateOverrides) => act(async () => void showState(aState(over)));
const settle = () => act(async () => new Promise<void>((resolve) => setTimeout(resolve)));
const sent = (url: string) => fetched.mock.calls.filter(([to]) => to === url).map(([, body]) => body);

test("addresses", () => {
  expect(parseRoute("")).toEqual({ page: "flight", args: [], query: {} });
  expect(parseRoute("#/flights/2026%2F1?tab=charts")).toEqual({ page: "flights", args: ["2026/1"], query: { tab: "charts" } });
  expect(href("flights", ["a b"], { tab: "log", empty: null })).toBe("#/flights/a%20b?tab=log");
});

test("flight computers come before other ports, danger before warnings", () => {
  expect(inOrder(PORTS).map((p) => p.device)).toEqual(["COM5", "COM1"]);
  const alert = (id: string, tone: Alert["tone"]): Alert => ({ id, tone, title: id, detail: "" });
  expect(byUrgency([alert("a", "warn"), alert("b", "danger"), alert("c", "warn")]).map((a) => a.id)).toEqual(["b", "a", "c"]);
});

test("the top bar says the phase, the battery and the recording in words", async () => {
  await show({ board: { phase: "BOOST", armed: true, battery: { volts: 7.02, level: 0.1, state: "low" } } });
  const { text } = await render(<TopBar />);
  for (const word of ["Teensy on COM5", "Live", "Boost", "7.02V", "Low", "1:24"]) expect(text()).toContain(word);
  await show({ board: { battery: { volts: 0, level: 0, state: "none" } }, recording: { error: "The disk is full" } });
  expect(text()).toContain("USB only");
  expect(text()).toContain("Failed");
  await show({ link: { status: "stale", age: 3 } });
  expect(text()).toContain("Stale3 s");
  await act(async () => {
    useLiveStore.setState({ server: "offline" });
    refreshLiveness();
  });
  expect(text()).toContain("Not running");
});

const button = () => [...document.querySelectorAll("button")].find((b) => b.textContent?.startsWith("DISARM"));

test("the disarm button is there from arming on, and stays when the link is lost", async () => {
  await show();
  const { text } = await render(<Disarm />);
  expect(button()).toBeUndefined();
  expect(text()).toContain("Not armed");
  await show({ board: { phase: "ARMED", armed: true } });
  await click(button()!);
  expect(sent("POST /api/command")).toEqual([{ name: "disarm", args: {} }]);
  await show({ link: { status: "lost" }, board: { phase: null, armed: false }, can: { disarm: "The cable is out" } });
  expect(button()!.disabled).toBe(true);
  await show({ link: { status: "live" }, board: { phase: "IDLE" } });
  expect(button()).toBeUndefined();
  // Nobody can disarm a recording.
  await show({ link: { source: "replay" }, board: { phase: "BOOST", armed: true } });
  expect(button()).toBeUndefined();
});

test("the shortcut disarms from a text field in a dialog, whatever the page thinks of the phase", async () => {
  await show();
  await render(
    <>
      <Disarm />
      <Dialog title="Something else" onClose={() => {}}>
        <TextField value="" onChange={() => {}} />
      </Dialog>
    </>,
  );
  await press(document.querySelector("dialog input")!, ".", { ctrlKey: true });
  expect(sent("POST /api/command")).toEqual([{ name: "disarm", args: {} }]);
  await show({ board: { phase: "ARMED", armed: true } });
  // Over the dialog, where it can be pressed.
  expect(button()!.closest("dialog")).not.toBeNull();
});

test("the connection menu: one press connects a flight computer, and only other ports have a baud rate", async () => {
  await show({ link: { status: "closed", source: null, label: "", port: null } });
  const { get } = await render(<ConnectionMenu />);
  await click(get("button"));
  await settle();
  const rows = [...document.querySelectorAll("button")].filter((b) => b.textContent?.endsWith("Connect"));
  expect(rows.map((b) => b.textContent)).toEqual(["Teensy 4.1 flight computerCOM5Connect", "Communications portCOM1Connect"]);
  await click(rows[1]!);
  await settle();
  expect(sent("POST /api/connect")).toEqual([{ source: "serial", port: "COM1", baud: 115_200 }]);
  await click(get("button"));
  await settle();
  await click([...document.querySelectorAll("button")].find((b) => b.textContent?.startsWith("Teensy 4.1"))!);
  await settle();
  expect(sent("POST /api/connect")[1]).toEqual({ source: "serial", port: "COM5" });
});

test("what a page shows without a flight computer", async () => {
  await show(NO_LINK);
  const { text, container } = await render(<NothingConnected />);
  await settle();
  expect(text()).toContain("No flight computer connected");
  await click([...container.querySelectorAll("button")].find((b) => b.textContent === "Use the simulated board")!);
  expect(sent("POST /api/connect")).toEqual([{ source: "sim", firmware: 2 }]);
  await show({ link: { status: "waiting" } });
  expect(text()).toContain("Waiting for Teensy on COM5");
  await show({ link: { status: "closed", source: "replay", label: "Flight of 12 January" } });
  expect(text()).toContain("The replay is over");
});

test("a port that the station cannot open by itself: the reason is where one looks", async () => {
  await show({ link: { ...NO_LINK.link, error: "COM5 is in use by another program" } });
  const { text, container } = await render(
    <>
      <ConnectionMenu />
      <Alerts />
    </>,
  );
  expect(container.querySelector("button")!.textContent).toBe("COM5 is in use by another programNot connected");
  expect(container.querySelector("[role=alert]")!.textContent).toBe("The flight computer cannot be openedCOM5 is in use by another program. It is tried again by itself.");
  // Once it can be opened, nothing of it stays.
  await show(NO_LINK);
  expect(text()).toBe("Flight computerNot connected");
});

test("a port that was pressed and cannot be opened: the reason is below it", async () => {
  vi.stubGlobal("fetch", async (url: string) => (url === "/api/ports" ? new Response(JSON.stringify(PORTS)) : new Response(JSON.stringify({ detail: "COM1 is in use by another program." }), { status: 409 })));
  await show(NO_LINK);
  const { container } = await render(<NothingConnected />);
  await settle();
  const row = () => [...container.querySelectorAll("button")].find((b) => b.textContent?.includes("COM1"))!;
  await click(row());
  await settle();
  expect(row().parentElement!.textContent).toContain("COM1 is in use by another program.");
});

test("simulated and replayed data is marked on every page", async () => {
  await show();
  const { text, container } = await render(<SourceBand />);
  expect(text()).toBe("");
  await show({ link: { source: "sim", label: "Simulated board" }, sim: { nozzle: [0.4, -0.3], chute: { angle: 21.5, released: false }, lean: [0, 0], battery: true, card: true, mount: "xy", fault: null } });
  expect(text()).toContain("No real rocket is connected");
  await click(container.querySelector("button")!);
  await click([...document.querySelectorAll("button")].find((b) => b.textContent === "Light the motor")!);
  expect(sent("POST /api/sim")).toEqual([{ launch: true }]);
  expect(document.body.textContent).toContain("21.5°, holding");
  await show({ link: { source: "replay", label: "Flight of 12 January", progress: { time: 12, duration: 84 } } });
  expect(text()).toContain("Replay");
  expect(text()).toContain("1:24");
});

test("alerts: the worst in full, the names of others, and the strip stays for a moment", async () => {
  vi.useFakeTimers();
  const alerts: Alert[] = ["Battery low", "No memory card", "Sensor fault"].map((title, i) => ({ id: title, title, detail: "", tone: i === 2 ? "danger" : "warn" }));
  await show({ alerts });
  const { text } = await render(<Alerts />);
  expect(text()).toBe("Sensor faultBattery lowand 1 more");
  await show({ alerts: [] });
  expect(text()).toContain("No longer so");
  await act(async () => vi.advanceTimersByTime(5100));
  expect(text()).toBe("");
});

test("a board in ERROR: its reason and what the station can do about it, on every page", async () => {
  const problem = { title: "The board reports a fault", detail: "The gyroscope does not answer. Check its cable, then restart the board." };
  const action = { label: "Test the sensors", command: "run_tests", args: { ids: [0, 1] } } as const;
  await show({
    board: { phase: "ERROR", problem }, alerts: [{ id: "error", tone: "danger", ...problem }],
    checks: { auto: [{ id: "sensors", group: "Sensors", title: "Sensors", status: "fail", value: "Fault", detail: problem.detail, action, override: { on: false, refused: "The board refuses." } }] },
  });
  const { text, container } = await render(<Alerts />);
  expect(text()).toContain(problem.detail);
  expect(container.querySelector("a")!.textContent).toBe("Open Preflight");
  await click([...container.querySelectorAll("button")].find((b) => b.textContent === "Test the sensors")!);
  expect(sent("POST /api/command")).toEqual([{ name: "run_tests", args: { ids: [0, 1] } }]);
});

test("what is wrong with the connection itself", () => {
  expect(linkAlert("lost", 3, "COM5 has been unplugged")!.detail).toBe("COM5 has been unplugged. The port is opened again by itself as soon as it is back.");
  // A restart is no news.
  expect(linkAlert("stale", 2, null)).toBeNull();
  expect(linkAlert("stale", 6, null)!.title).toBe("The board has stopped answering");
  expect(linkAlert("closed", null, null)).toBeNull();
});

const Broken = () => {
  throw new Error("no such row");
};

test("a page that fails does not take the rest with it", async () => {
  vi.spyOn(console, "error").mockImplementation(() => {});
  const { text } = await render(
    <>
      <p>Top bar</p>
      <ErrorBoundary>
        <Broken />
      </ErrorBoundary>
    </>,
  );
  expect(text()).toContain("Top bar");
  expect(text()).toContain("no such row");
});

test("the whole application, with a server that is not there", async () => {
  class NoSocket {
    onclose?: () => void;
    readyState = 0;
    constructor() {
      setTimeout(() => this.onclose?.());
    }
    close() {}
  }
  vi.stubGlobal("WebSocket", NoSocket);
  useLiveStore.setState({ server: "connecting", state: null });
  const { text, get } = await render(<App />);
  for (let i = 0; i < 100 && !text().includes("program is not running"); i++) await act(async () => new Promise((r) => setTimeout(r, 20)));
  expect(text()).toContain("The ground station program is not running");
  expect(document.documentElement.dataset.stale).toBe("gone");
  expect([...document.querySelectorAll("nav a")].map((a) => a.textContent)).toEqual(["Flight", "Preflight", "Servos", "Gains", "Flights", "Link"]);
  await press(get("nav"), "k", { ctrlKey: true });
  const search = document.querySelector<HTMLInputElement>("dialog input")!;
  await type(search, "calibration");
  expect(document.querySelector("dialog")!.textContent).toContain("Servos");
});
