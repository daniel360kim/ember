// @vitest-environment jsdom
import { act } from "react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { drawNothing } from "@studio/test/canvas";
import { click, render } from "@studio/test/render";
import type { Check } from "@/api/types";
import { events } from "@/live/store";
import "@/test/browser";
import { sendRows, startSession } from "@/test/rows";
import { aState, showState, type StateOverrides } from "@/test/state";
import { useChoice } from "./choice";
import FlightPage from "./index";

const sent: unknown[] = [];

beforeEach(() => {
  drawNothing(300, 200);
  sent.length = 0;
  vi.stubGlobal("fetch", async (_: string, init: RequestInit) => {
    sent.push(JSON.parse(init.body as string));
    return new Response(JSON.stringify({ ok: true, message: "Done" }));
  });
  startSession();
});
afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const show = (over?: StateOverrides) => act(async () => void showState(aState(over)));
const check = (id: string, status: Check["status"], title: string): Check => ({ id, group: "", title, status, value: null, detail: "", action: null, override: null });

async function page(over?: StateOverrides) {
  showState(aState(over));
  const view = await render(<FlightPage />);
  const button = (name: string) => [...document.querySelectorAll("button")].find((b) => b.textContent?.trim() === name)!;
  return { ...view, button };
}

test("on the ground: what is not ready, the worst first, and Set zero here", async () => {
  const auto = [check("a", "ok", "Fine"), check("b", "warn", "Doubtful"), check("c", "unknown", "Not tried"), check("d", "fail", "Broken"), check("e", "warn", "Odd")];
  const { text, button, container } = await page({ checks: { auto, open: 2 } });
  expect([...container.querySelectorAll("ul li")].map((li) => li.textContent).filter((t) => /Broken|Doubtful|Odd|And/.test(t!))).toEqual([
    "BrokenFault", "DoubtfulNot known", "OddNot known", "And 1 more. 2 own items not ticked.",
  ]);
  expect(text()).not.toContain("Fine");
  await click(button("Set zero here"));
  expect(sent).toEqual([{ name: "zero", args: {} }]);
});

test("the reason why it cannot be armed stands below the button", async () => {
  const { text, button } = await page({ can: { arm: "The board reports a fault." } });
  expect(text()).toContain("The board reports a fault.");
  expect(button("Arm").disabled).toBe(true);
});

test("the emphasis follows the phase", async () => {
  const { text } = await page({ board: { phase: "ARMED", armed: true, phases: [{ phase: "ARMED", t: 80 }] } });
  expect(text()).toContain("Waiting for the launchFor 0:04");
  const phases = [{ phase: "ARMED" as const, t: 80 }, { phase: "BOOST" as const, t: 82 }];
  await show({ board: { phase: "BOOST", armed: true, phases } });
  expect(text()).toContain("Since launch2.2 s");
  expect(text()).toContain("Parachute not released yet");
  expect(text()).not.toContain("Before arming");
  await act(async () => sendRows("fast", [{ t: 82 }, { t: 82.5, altitude: 30, climb: 40 }, { t: 83, altitude: 0 }, { t: 84, altitude: 0 }]));
  await show({ board: { phase: "LANDED", armed: true, deployed: true, highest: 31.2, phases: [...phases, { phase: "LANDED", t: 84 }] } });
  expect(text()).toContain("31.2");
  expect(text()).toContain("In the air0.5");
  expect(text()).toContain("The recording is under Flights once you disconnect");
});

test("the newest event is on top, with its reason", async () => {
  const at = "2026-01-14T10:15:03.120Z";
  events.clear();
  events.append([
    { n: 1, at, t: 1, kind: "command", tone: "ok", text: "Set zero", detail: "" },
    { n: 2, at, t: 2, kind: "command", tone: "danger", text: "Arm", detail: "The board did not answer." },
  ]);
  const { get } = await page();
  expect([...get("[role=log]").children].map((li) => li.textContent)).toEqual(["Arm10:15:03The board did not answer.", "Set zero10:15:03"]);
});

test("one can choose what the charts show, but not nothing", async () => {
  const { button, container } = await page();
  const titles = () => useChoice.getState().charts;
  expect(titles()).toEqual(["altitude", "attitude"]);
  const pick = async (name: string) => {
    await click(button("Choose charts"));
    await click([...document.querySelectorAll("[role^=menuitem]")].find((item) => item.textContent === name)!);
  };
  await pick("Voltages");
  expect(container.textContent).toContain("Voltages");
  await pick("Voltages");
  await pick("Attitude");
  await pick("Altitude and climb");
  expect(titles()).toEqual(["altitude"]);
});

test("without a flight computer it says how to get one", async () => {
  const { text } = await page({ link: { status: "closed", source: null, label: "", port: null } });
  expect(text()).toContain("No flight computer connected");
});
