// @vitest-environment jsdom
import { act } from "react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { drawNothing } from "@studio/test/canvas";
import { click, press, render } from "@studio/test/render";
import "../test/browser";
import { sendRows, startSession } from "../test/rows";
import { aState, showState } from "../test/state";
import { useChartView } from "./chartview";
import { Lamp } from "./Lamp";
import { Level } from "./Level";
import { ChartControls, csvOf, FlightChart, LiveChart, type ChartLine } from "./LiveChart";
import { NozzlePad } from "./NozzlePad";
import { RocketView } from "./RocketView";
import { Timeline } from "./Timeline";
import { Reading, Value } from "./Value";

beforeEach(() => {
  drawNothing(240, 240);
  showState(aState());
  startSession();
});
afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const pointer = (element: Element, what: string, clientX: number, clientY: number) =>
  act(async () => element.dispatchEvent(new MouseEvent(what, { bubbles: true, button: 0, clientX, clientY })) as unknown as void);

test("dragging the nozzle: up on the pad is a negative y", async () => {
  const [drag, drop] = [vi.fn(), vi.fn()];
  const { get } = await render(<NozzlePad command={[0, 0]} onDrag={drag} onDrop={drop} reading />);
  const pad = get("svg");
  // The square of 5 degrees has 192 of the 240 pixels.
  await pointer(pad, "pointerdown", 120, 120);
  await pointer(pad, "pointermove", 120 + 96, 120 - 48);
  await pointer(pad, "pointermove", 1000, 120 - 48);
  await pointer(pad, "pointerup", 1000, 120 - 48);
  expect(drag.mock.calls).toEqual([[0, 0], [5, -2.5], [5, -2.5]]);
  expect(drop.mock.calls).toEqual([[5, -2.5]]);
  await act(async () => pad.dispatchEvent(new MouseEvent("dblclick", { bubbles: true })) as unknown as void);
  expect(drop).toHaveBeenLastCalledWith(0, 0);
  await press(pad, "ArrowUp");
  expect(drop).toHaveBeenLastCalledWith(0, -0.1);
});

test("a pad that is disabled or only for looking at does not move anything", async () => {
  const drag = vi.fn();
  const { get } = await render(<NozzlePad command={[1, -2]} onDrag={drag} disabled="Only on the ground and disarmed" />);
  await pointer(get("svg"), "pointerdown", 200, 100);
  await press(get("svg"), "ArrowUp");
  expect(drag).not.toHaveBeenCalled();
  expect(get("figure").getAttribute("data-tip")).toBe("Only on the ground and disarmed");
  expect(get("svg").getAttribute("aria-label")).toBe("Nozzle at 1.00 and -2.00 degrees");
});

test("the level says the tilt and can be leaned by hand", async () => {
  const lean = vi.fn();
  const { get, text } = await render(<Level lean={[3, -4]} reading onLean={lean} />);
  expect(text()).toContain("5.0°");
  const dot = get("svg g circle");
  expect(Number(dot.getAttribute("cx"))).toBeGreaterThan(0);
  expect(Number(dot.getAttribute("cy"))).toBeGreaterThan(0); // towards -Y, which is down
  await pointer(get("svg"), "pointerdown", 120, 60);
  const [x, y] = lean.mock.calls[0]![0];
  expect(x).toBe(0);
  expect(y).toBeGreaterThan(5);
  await press(get("svg"), "ArrowRight");
  expect(lean).toHaveBeenLastCalledWith([4, -4]);
});

test("values from the board can be dimmed and hidden, others stay", async () => {
  const { get, container } = await render(
    <>
      <Reading label="Altitude" value={12} of="altitude" />
      <Value value={3} of="altitude" still />
      <Lamp title="Memory card" word="Missing" tone="warn" />
    </>,
  );
  expect(get(".live").textContent).toContain("12.0");
  expect(container.querySelectorAll(".live")).toHaveLength(2);
  expect(container.textContent).toContain("Missing");
});

test("a phase in the timeline leads to its time", async () => {
  const pick = vi.fn();
  const { container } = await render(<Timeline phases={[{ phase: "IDLE", t: 0 }, { phase: "BOOST", t: 4 }, { phase: "COAST", t: 6 }]} onPick={pick} />);
  const buttons = [...container.querySelectorAll("button")];
  expect(buttons.map((b) => b.textContent)).toEqual(["Idle4.0 s", "Boost2.0 sT+0.0 s", "CoastT+2.0 s"]);
  await click(buttons[1]!);
  expect(pick).toHaveBeenCalledWith(4);
});

const LINES: ChartLine[] = [{ column: "altitude", label: "Altitude", of: "altitude" }, { column: "nothing", label: "Nothing", of: "altitude" }];

test("a live chart follows, and holds while rows keep coming", async () => {
  function Page() {
    const view = useChartView(10);
    return (
      <>
        <ChartControls view={view} />
        <LiveChart title="Altitude" lines={LINES} view={view} />
      </>
    );
  }
  const { text, container } = await render(<Page />);
  expect(text()).toContain("No data yet");
  await act(async () => sendRows("fast", Array.from({ length: 1500 }, (_, i) => ({ t: i * 0.02, altitude: i }))));
  expect(text()).toContain("1,475"); // the last half second that is over
  const hold = [...container.querySelectorAll("button, [role=radio]")].find((b) => b.textContent === "Hold")!;
  await click(hold);
  await act(async () => {
    sendRows("fast", [{ t: 40, altitude: 7 }]);
    await new Promise((r) => setTimeout(r, 100));
  });
  expect(text()).toContain("1,475");
});

test("a saved table has every row between two times, and nothing where the data have a gap", () => {
  const columns: Record<string, number[]> = { t: [0, 0.02, 0.04, 0.06], altitude: [0, 1.5, NaN, 2] };
  const source = { length: 4, column: (name: string) => columns[name] ?? null };
  expect(csvOf(source, [LINES[0]!], 0.01, 0.06).trim().split(/\r?\n/)).toEqual(["Time (s),Altitude (m)", "0.02,1.5", "0.04,", "0.06,2"]);
  expect(csvOf(source, [LINES[0]!], -Infinity, Infinity).trim().split(/\r?\n/)).toHaveLength(5);
});

test("a recorded flight uses the same chart", async () => {
  const flight = { length: 3, column: (name: string) => ({ t: [0, 1, 2], altitude: [0, 5, 9] })[name] ?? null };
  const { text } = await render(<FlightChart title="Altitude" lines={LINES} flight={flight} phases={[{ phase: "BOOST", t: 1 }]} />);
  expect(text()).toContain("9");
  expect(text()).not.toContain("No data yet");
});

test("without WebGL the level takes the place of the rocket", async () => {
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
  await act(async () => sendRows("fast", [{ t: 0, lean_x: 3, lean_y: 4 }]));
  const { text } = await render(<RocketView source="live" />);
  expect(text()).toContain("5.0°");
  expect(text()).toContain("WebGL");
});
