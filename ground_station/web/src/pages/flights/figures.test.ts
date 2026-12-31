import { expect, test } from "vitest";
import type { Columns } from "@/live";
import { plansFor } from "./charts";
import { factsOf, nozzleUse } from "./figures";
import { flownOf, legsOf, partsOf, type PhaseStart } from "./legs";
import { full, when } from "./words";

const phases = (...list: [PhaseStart["phase"], number][]): PhaseStart[] => list.map(([phase, t]) => ({ phase, t }));
const table = (length: number, columns: Record<string, (i: number) => number>): Columns => {
  const made = Object.fromEntries(Object.entries(columns).map(([name, value]) => [name, Float64Array.from({ length }, (_, i) => value(i))]));
  return { length, column: (name) => made[name] ?? null };
};

/** On the pad until 10 s, burnout at 12 s, highest point (40 m) at 15 s, down at 5 m/s, landed at 23 s and noticed at 25 s. */
const FLIGHT = phases(["IDLE", 0], ["ARMED", 5], ["BOOST", 10], ["COAST", 12], ["DESCENT", 15], ["LANDED", 25]);
const rows = table(301, {
  t: (i) => i / 10,
  altitude: (i) => (i < 100 ? 0 : i <= 150 ? (i - 100) * 0.8 : Math.max(0, 40 - (i - 150) / 2)),
  climb: (i) => (i < 100 || i > 230 ? 0 : i <= 150 ? 8 : -5),
  tilt: (i) => (i === 110 ? 6 : i === 140 ? 9 : i > 150 ? 80 : 1),
  accel_x: () => 0, accel_y: () => 0, accel_z: (i) => (i === 105 ? 4 : i === 151 ? 9 : 1),
  gimbal_x: (i) => (i >= 105 && i < 108 ? 5 : 0), gimbal_y: () => 0,
});

test("a recording can hold several flights, and arming without one", () => {
  const all = phases(
    ["IDLE", 0], ["ARMED", 2], ["IDLE", 4], ["ARMED", 6], ["BOOST", 9], ["DESCENT", 15], ["LANDED", 30], ["IDLE", 40], ["ARMED", 50], ["BOOST", 52],
  );
  expect(legsOf(all, 60)).toMatchObject([{ launch: 9, start: 4, end: 40 }, { launch: 52, start: 40, end: 60 }]);
  expect(legsOf(all.slice(0, 3), 5)).toMatchObject([{ launch: null, start: 0, end: 5 }]);
  expect(legsOf([], 5)).toEqual([{ phases: [], launch: null, start: 0, end: 5 }]);
});

test("the launch is at zero, and the parts of the flight around it", () => {
  const flown = flownOf(rows, legsOf(FLIGHT, 30)[0]!);
  expect(flown.rows.column("t")![100]).toBe(0);
  expect(flown.phases.find((p) => p.phase === "COAST")!.t).toBe(2);
  expect(partsOf(flown).map((p) => [p.value, ...p.range])).toEqual([["burn", -0.5, 2.5], ["climb", -0.5, 6], ["flight", -2, 17], ["all", -10, 20]]);
  // A file that ends in the boost shows no end of it.
  const torn = flownOf(rows, legsOf(FLIGHT.slice(0, 3), 11)[0]!);
  expect(partsOf(torn).map((p) => p.value)).toEqual(["flight", "all"]);
});

test("the figures leave out what the parachute does", () => {
  const facts = factsOf(flownOf(rows, legsOf(FLIGHT, 30)[0]!));
  expect(facts.highest).toEqual({ value: 40, t: 5 });
  expect(facts.burn).toBe(2);
  expect(facts.tilt).toEqual({ value: 9, t: 4 });
  expect(facts.tiltUnderPower).toEqual({ value: 6, t: 1 });
  expect(facts.acceleration!.value).toBe(4);
  expect(facts.sink).toBe(5); // although the board noticed the landing two seconds late
  expect(facts.nozzle).toMatchObject({ largest: 5, limit: 5, round: false });
  expect(facts.nozzle!.atLimit).toBeCloseTo(0.3);
});

test("the limit of the nozzle is read off the curve, on each axis or in any direction", () => {
  const t = Float64Array.from({ length: 200 }, (_, i) => i / 100);
  const use = (x: (i: number) => number, y: (i: number) => number, burned = 200) => nozzleUse(t, 0, burned, 200, x, y);
  const wave = (size: number) => (i: number) => size * Math.sin(i / 15);
  const cut = (value: number) => Math.max(-5, Math.min(5, value));
  expect(use(wave(3), wave(1))).toMatchObject({ limit: null, atLimit: 0 }); // a peak is no limit
  expect(use((i) => cut(wave(9)(i)), wave(2))).toMatchObject({ limit: 5, round: false });
  // The direction goes around while the angle stays: only a polar mount does that.
  expect(use((i) => 7 * Math.cos(i / 15), (i) => 7 * Math.sin(i / 15))).toMatchObject({ limit: 7, round: true });
  // Held back only in the coast: the limit is known, and the burn never touched it.
  const late = use((i) => (i < 100 ? 2 : 5), () => 0, 100)!;
  expect(late).toMatchObject({ largest: 2, limit: 5, atLimit: 0 });
});

test("charts are there for what is in the file, and one for each line of two flights", () => {
  const sd = plansFor((column) => column !== "battery", null).map((p) => p.id);
  expect(sd).toContain("pressure");
  expect(sd).not.toContain("battery");
  const compared = plansFor(() => true, { name: "First", color: "red" });
  expect(compared.map((p) => p.id)).toEqual(expect.arrayContaining(["tilt", "lean_x", "gimbal_y"]));
  expect(compared.every((p) => p.lines.length === 1 && p.lines[0]!.label === "First")).toBe(true);
});

test("dates and reasons", () => {
  const now = new Date("2026-12-31T12:00:00");
  expect(when("2026-12-31T09:05:00", now)).toBe("Today, 09:05");
  expect(when("2026-12-30T09:05:00", now)).toBe("30 Dec, 09:05");
  expect(when("2025-12-31T09:05:00", now)).toBe("31 Dec 2025, 09:05");
  expect([full("Broken"), full("Broken."), full("Is it in?")]).toEqual(["Broken.", "Broken.", "Is it in?"]);
});
