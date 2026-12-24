import { expect, test } from "vitest";
import list from "../../../../mock/fixtures/channels.json";
import type { ChannelInfo } from "../../../api/types";
import { flightOf } from "../../../test/flight";
import { channelGroups, limitsFor, magnitudes, plansFor, seriesFor, spansOf, type Drawn } from "./charts";

const channels = list as unknown as Record<string, ChannelInfo>;
const flight = flightOf({
  time: [0, 1, 2],
  channels: { tilt: [0, 1, 2], gimbal: [[3, 4], [0, 0], [0, 1]], gimbal_command: [[3, 4], [0, 0], [0, 1]], altitude: [0, 1, 2], nav_altitude: [0, 1, 2] },
});
const recorded = new Set(flight.channels);
const drawn = (id: string, color: string): Drawn => ({ id, name: id, flight, color });

test("a command and an estimate share the chart of what they belong to", () => {
  const plans = plansFor(["tilt", "gimbal_command", "gimbal", "nav_altitude", "mach"], channels, recorded, false);
  expect(plans.map((p) => [p.id, p.channels])).toEqual([["tilt", ["tilt"]], ["gimbal", ["gimbal", "gimbal_command"]], ["nav_altitude", ["nav_altitude"]]]);
  const lines = seriesFor(plans[1]!, [drawn("a", "red")], channels);
  expect(lines.map((l) => [l.label, l.dashed ?? false])).toEqual([["x", false], ["y", false], ["x command", true], ["y command", true]]);
  expect(lines[2]!.color).toBe(lines[0]!.color); // same axis, same colour
});

test("compared flights have a colour each, and components a chart each", () => {
  const plans = plansFor(["tilt", "gimbal", "gimbal_command"], channels, recorded, true);
  expect(plans.map((p) => p.id)).toEqual(["tilt", "gimbal.0", "gimbal.1"]);
  const lines = seriesFor(plans[2]!, [drawn("a", "red"), drawn("b", "blue")], channels);
  expect(lines.map((l) => [l.id, l.color, Array.from(l.y as Float32Array)])).toEqual([["a", "red", [4, 0, 1]], ["b", "blue", [4, 0, 1]]]);
});

test("offers what was recorded, in the groups of the server", () => {
  const groups = channelGroups(channels, recorded);
  expect(groups.map(([group]) => group)).toEqual(["Trajectory", "Attitude", "Control", "Navigation"]);
});

test("shows the gimbal limit only when it matters", () => {
  expect(limitsFor("gimbal", { limit: 0.08, largest: 0.02, steered: true })).toEqual([]);
  expect(limitsFor("gimbal", { limit: 0.08, largest: 0.07, steered: true })).toHaveLength(2);
  expect(limitsFor("stability", { limit: null, largest: 0, steered: false })).toHaveLength(1);
  expect(limitsFor("computer_state", { limit: 0.08, largest: 0, steered: true })[1]).toEqual({ y: 2, label: "boost" });
});

test("a vector is coloured by its length", () => {
  expect(Array.from(magnitudes(flight, "gimbal")!)).toEqual([5, 0, 1]);
  expect(magnitudes(flight, "mach")).toBeNull();
});

test("parts of a flight that make a difference to look at", () => {
  const long = flightOf({ time: [0, 10, 100] });
  expect(spansOf(long, { burnout: 3, apogee: 20 }).map((s) => [s.value, s.range[1]])).toEqual([["burn", 3.02], ["climb", 20.5], ["all", 100]]);
  expect(spansOf(long, { burnout: null, apogee: 98 }).map((s) => s.value)).toEqual(["all"]);
});
