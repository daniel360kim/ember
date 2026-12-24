import { expect, test } from "vitest";
import type { RunInfo } from "../api/types";
import { ofSeveralVehicles, runDuration, timeLeft } from "./run";

const run = { id: "r", kind: "train", name: "r", status: "running", created: "2026-01-01T00:00:00Z", started: "2026-01-01T00:00:00Z", progress: 0.25, summary: {} } as RunInfo;
const now = Date.parse("2026-01-01T00:01:00Z");

test("time left follows the pace so far", () => {
  expect(runDuration(run, now)).toBe(60);
  expect(timeLeft(run, now)).toBe(180);
  expect(timeLeft({ ...run, progress: 0.001 }, now)).toBeNull();
  expect(timeLeft({ ...run, status: "done", ended: "2026-01-01T00:00:30Z" }, now)).toBeNull();
  expect(runDuration({ ...run, ended: "2026-01-01T00:00:30Z" }, now)).toBe(30);
  expect(runDuration({ ...run, started: undefined }, now)).toBeNull();
});

test("a list names the vehicles if there are several", () => {
  expect(ofSeveralVehicles([{ vehicle: "Atlas" }, { vehicle: "Atlas" }])).toBe(false);
  expect(ofSeveralVehicles([{ vehicle: "Atlas" }, {}, { vehicle: null }])).toBe(false); // runs of older versions do not say
  expect(ofSeveralVehicles([{ vehicle: "Atlas" }, { vehicle: "Sparrow" }])).toBe(true);
});
