import { expect, test } from "vitest";
import type { Check } from "@/api/types";
import { aState, type StateOverrides } from "@/test/state";
import { lampsOf } from "./lamps";

const lamp = (title: string, over?: StateOverrides) => lampsOf(aState(over)).find((l) => l.title === title)!;
const check = (id: string, status: Check["status"], value: string | null = null): StateOverrides => ({
  checks: { auto: [{ id, status, value, group: "", title: id, detail: "What the station says", action: null, override: null }] },
});

test("on the bench everything is said in words", () => {
  expect(lampsOf(aState()).map((l) => `${l.title}: ${l.word}`)).toEqual([
    "SD card: Ready", "Sensors: Working", "Parachute: Stowed", "Nozzle: Centered", "Motion: Still", "Battery: 8.10 V",
  ]);
});

test("good or bad is what the station says, and a lamp leads to where it can be helped", () => {
  expect(lamp("SD card", { board: { sdCard: false }, ...check("card", "fail") })).toEqual({ title: "SD card", word: "Missing", tone: "danger", hint: "What the station says", href: "#/preflight" });
  expect(lamp("SD card", { board: { logging: "idle" }, ...check("card", "fail") }).word).toBe("Not logging");
  expect(lamp("Sensors", check("sensors", "fail", "Barometer")).word).toBe("Barometer");
  expect(lamp("Motion", { board: { sensorError: true } }).word).toBe("Not known");
  expect(lamp("SD card", check("card", "ok")).href).toBeUndefined();
  // Nobody can go to the rocket now.
  expect(lamp("SD card", { board: { phase: "BOOST" }, ...check("card", "fail") }).href).toBeUndefined();
});

test("without a battery there is a word for it, and a warning only once it is armed", () => {
  const battery = { volts: 0, level: 0, state: "none" } as const;
  expect(lamp("Battery", { board: { battery }, ...check("battery", "warn") })).toMatchObject({ word: "USB only", tone: "neutral" });
  expect(lamp("Battery", { board: { battery, armed: true, phase: "ARMED" }, ...check("battery", "warn") }).tone).toBe("warn");
  expect(lamp("Battery", { board: { battery: { volts: 6.8, level: 0.1, state: "low" } } }).word).toBe("Low, 6.80 V");
});

test("the parachute that is not out on the way down is the worst", () => {
  expect(lamp("Parachute", { board: { phase: "DESCENT" } })).toMatchObject({ word: "Not released", tone: "danger" });
  expect(lamp("Parachute", { board: { phase: "DESCENT", deployed: true } })).toMatchObject({ word: "Released", tone: "accent" });
  expect(lamp("Parachute", { servos: { chuteOpen: true } }).word).toBe("Not stowed");
});

test("what the nozzle does", () => {
  expect(lamp("Nozzle", { board: { steering: true } }).word).toBe("Steering");
  expect(lamp("Nozzle", { servos: { held: { chute: false, j6: true, j7: false } } }).word).toBe("Held");
  expect(lamp("Nozzle", { board: { gimbal: [1, 0] } }).word).toBe("Off center");
});
