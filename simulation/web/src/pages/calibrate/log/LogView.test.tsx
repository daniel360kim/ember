// @vitest-environment jsdom
import { beforeAll, expect, test } from "vitest";
import type { VehicleSpec } from "../../../api/specs";
import type { LogReading, LogSignal } from "../../../api/types";
import { drawNothing } from "../../../test/canvas";
import { render } from "../../../test/render";
import type { LogSettings } from "../page";

let LogView: (typeof import("./LogView"))["LogView"];

beforeAll(async () => {
  drawNothing(800, 600);
  ({ LogView } = await import("./LogView")); // uPlot looks at the screen as it loads
});

const signal = (label: string, value: number[]): LogSignal => ({ label, unit: "", display_unit: "", display_scale: 1, group: "", source: label, rate: 1, noise: 0, time: value.map((_, i) => i), value });
const log = (signals: Record<string, LogSignal>): LogReading => ({
  id: "flight.csv", path: "configs/logs/flight.csv", columns: ["t", "x"], preview: [["0", "1"]], guesses: {}, scales: {}, signals, liftoff: null, apogee: null, notes: [], problem: { key: "launch", text: "no launch found" }, quantities: {}, simulated: null,
});

test("a log without a launch asks to read the liftoff off its signals, if there are any to be seen", async () => {
  const view = async (signals: Record<string, LogSignal>) => (await render(<LogView log={log(signals)} settings={{ how: { columns: {}, scales: {}, time_offset: null } } as unknown as LogSettings} vehicle={{ stages: [] } as unknown as VehicleSpec} />)).text();
  const seen = await view({ altitude: signal("Altitude", [0, 1, 0]) });
  expect(seen).toContain("read off when the signals start to change");
  expect(seen).toContain("Signals");
  const unseen = await view({ latitude: signal("Latitude", [39.1, 39.2]), longitude: signal("Longitude", [-8.1, -8.2]) });
  expect(unseen).toContain("set the liftoff by hand in the setup");
  expect(unseen).not.toContain("read off");
  expect(unseen).not.toContain("Signals");
});
