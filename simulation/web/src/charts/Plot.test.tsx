// @vitest-environment jsdom
import { act } from "react";
import { beforeAll, expect, test, vi } from "vitest";
import { Playback } from "../playback/playback";
import { render } from "../test/render";

const [WIDTH, HEIGHT] = [500, 200];

/** Layout and drawing, of which jsdom has no idea. */
beforeAll(() => {
  const nothing = () => {};
  vi.stubGlobal("ResizeObserver", class {
    observe = nothing;
    disconnect = nothing;
  });
  vi.stubGlobal("matchMedia", () => ({ addEventListener: nothing, removeEventListener: nothing }));
  const ink = new Proxy({}, { get: (_, name) => (name === "measureText" ? () => ({ width: 10 }) : nothing), set: () => true });
  vi.stubGlobal("Path2D", function Path2D() {
    return ink;
  });
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(ink as never);
  vi.spyOn(Element.prototype, "clientWidth", "get").mockReturnValue(WIDTH);
  vi.spyOn(Element.prototype, "clientHeight", "get").mockReturnValue(HEIGHT);
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 0, WIDTH, HEIGHT));
});

test("a click moves the playback, and dragging out a selection does not", async () => {
  const { LineChart } = await import("./LineChart"); // uPlot looks at the screen as it loads
  const playback = new Playback(0, 10);
  const x = Array.from({ length: 11 }, (_, i) => i);
  const { get } = await render(<LineChart title="Tilt" x={x} xLabel="Time (s)" series={[{ id: "a", label: "a", y: x }]} playback={playback} />);
  const mouse = (type: string, at: number) => act(async () => void get(".u-over").dispatchEvent(new MouseEvent(type, { bubbles: true, clientX: at, clientY: 60 })));

  for (const type of ["mousemove", "mousedown", "mouseup", "click"]) await mouse(type, 203); // between two samples
  const clicked = playback.time;
  expect(clicked).toBeGreaterThan(3);
  expect(clicked).toBeLessThan(6);

  for (const [type, at] of [["mousedown", 100], ["mousemove", 300], ["mouseup", 300], ["click", 300]] as const) await mouse(type, at);
  expect(playback.time).toBe(clicked);
});
