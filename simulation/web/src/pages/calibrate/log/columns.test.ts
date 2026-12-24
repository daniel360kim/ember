import { expect, test } from "vitest";
import type { LogReading } from "../../../api/types";
import { assign, columnRows, readingNow, rescale, unitChoice, unitOptions } from "./columns";

const log = {
  columns: ["Time (s)", "Alt (ft)", "Accel_G", "Beeps"], preview: [["0", "1.5", "1.0", "yes"], ["0.1", "2.5", "1.1", "no"]],
  guesses: { time: "Time (s)", altitude: "Alt (ft)" }, scales: { altitude: 0.3048 },
  quantities: { time: { label: "Time", unit: "s", group: "Clock" }, altitude: { label: "Altitude", unit: "m", group: "Barometer" }, "position.up": { label: "Height", unit: "m", group: "Receiver" }, "specific_force.z": { label: "Force", unit: "m/s^2", group: "Accelerometer" } },
} satisfies Partial<LogReading>;
const NOTHING = { columns: {}, scales: {}, time_offset: null };

test("every column of the file has a row, used or not", () => {
  const rows = columnRows(log, NOTHING);
  expect(rows.map((r) => [r.title, r.quantity, r.scale])).toEqual([["Time (s)", "time", 1], ["Alt (ft)", "altitude", 0.3048], ["Accel_G", null, 1], ["Beeps", null, 1]]);
  expect(rows[1]!.first).toEqual(["1.5", "2.5"]);
});

test("a correction keeps all that was right and takes the unit from the title", () => {
  const more = assign(log, NOTHING, "Accel_G", "specific_force.z");
  expect(more.columns).toEqual({ time: "Time (s)", altitude: "Alt (ft)", "specific_force.z": "Accel_G" });
  expect(more.scales).toEqual({ altitude: 0.3048, "specific_force.z": 9.80665 });
  // A quantity has one column, and a column is one thing.
  const moved = assign(log, more, "Alt (ft)", "position.up");
  expect(moved.columns).toEqual({ time: "Time (s)", "specific_force.z": "Accel_G", "position.up": "Alt (ft)" });
  expect(moved.scales["position.up"]).toBe(0.3048);
  expect(assign(log, moved, "Beeps", "position.up").columns).toMatchObject({ "position.up": "Beeps" });
  expect(assign(log, more, "Accel_G", null).columns).toEqual(log.guesses);
  expect(readingNow(log, more)).toMatchObject({ columns: more.columns });
});

test("units by name, turned around, and one that nobody knows", () => {
  const flipped = rescale(log, assign(log, NOTHING, "Accel_G", "specific_force.z"), "specific_force.z", -9.80665);
  const row = columnRows(log, flipped)[2]!;
  expect([row.scale, unitChoice(row), unitOptions(row).find((o) => o.value === unitChoice(row))!.label]).toEqual([-9.80665, 9.80665, "g"]);
  expect(unitOptions({ unit: "m", scale: 0.123 }).at(-1)).toEqual({ value: 0.123, label: "× 0.123" });
});
