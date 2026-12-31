import type { Check, CommandName, State, TestInfo } from "../api/types";
import { useLiveStore } from "../live/store";
import { refreshLiveness } from "../live/liveness";
import { heard } from "../live/store";

type Deep<T> = T extends (infer E)[] ? E[] : T extends object ? { [K in keyof T]?: Deep<T[K]> } : T;
export type StateOverrides = Deep<State>;

const COMMANDS: CommandName[] = [
  "arm", "disarm", "zero", "jog", "center", "servo_hold", "chute_unlock", "chute_lock", "chute_stow", "deploy_test", "save_servo", "save_mount", "read_servos", "steering", "read_gains",
  "write_gains", "run_tests", "stop_tests", "test_seen", "sd_list", "sd_download", "sd_cancel", "radio_rate",
];

const check = (id: string, group: string, title: string, value: string | null, detail: string): Check => ({ id, group, title, status: "ok", value, detail, action: null, override: null });

const test = (id: number, name: string, title: string, about: string, group: TestInfo["group"], actuator = false): TestInfo => ({
  id, name, title, about, group, actuator, verdict: null, detail: "", help: "", t: null, seen: null,
});

/** A flight computer on the bench: a Teensy on COM5 with a charged battery and a card, idle, upright, nothing to complain about. */
function calm(): State {
  return {
    link: {
      status: "live", source: "serial", label: "Teensy on COM5", port: "COM5", error: null, rate: 50, age: 0.01, rtt: 3, errors: { crc: 0, version: 0, length: 0 }, protocol: 2, progress: null,
      flight: null,
    },
    board: {
      t: 84.2, phase: "IDLE", phases: [{ phase: "IDLE", t: 0 }], armed: false, deployed: false, sdCard: true, sensorError: false, steering: false, logging: "idle",
      altitude: 0.1, climb: 0, highest: 0.4, tilt: 0.6, lean: [0.5, -0.3], spin: 1.2, gyro: [0.1, -0.1, 0], accel: [0.01, 0.01, 1], gimbal: [0, 0],
      battery: { volts: 8.1, level: 0.86, state: "ok" }, rails: { v6: 6.02, v5: 5.01, v3: 3.31 }, temperature: 24.5, loop: 640, uptime: 90, restarts: 0, still: true, problem: null,
    },
    can: Object.fromEntries(COMMANDS.map((name) => [name, null])) as State["can"],
    alerts: [],
    checks: {
      auto: [
        check("battery", "Power", "Battery", "8.10 V", "Enough for a flight."),
        check("sensors", "Sensors", "Sensors", null, "Gyroscope and barometer answer."),
        check("card", "Storage", "Memory card", null, "The flight will be logged."),
        check("upright", "Attitude", "Upright", "0.6°", "The rocket stands upright and still."),
      ],
      manual: [
        { id: "a", text: "Parachute packed", done: true, overridden: false },
        { id: "b", text: "Area clear", done: false, overridden: false },
      ],
      fail: 0, warn: 0, open: 1, overridden: 0,
    },
    servos: {
      known: "board", storable: true,
      mount: { kind: "xy", limit: 5, turn: 400, saved: true, range: null },
      j6: { center: 93.4, ratio: 4.2, sign: 1, low: 60, high: 125, saved: true, calibrated: true },
      j7: { center: 88.1, ratio: 4.2, sign: -1, low: 60, high: 120, saved: true, calibrated: true },
      chute: { stowed: 20, released: 110, low: 10, high: 120, saved: true, calibrated: true },
      held: { chute: false, j6: false, j7: false },
      angle: { chute: 20, j6: 93.4, j7: 88.1 }, step: 0.1,
      chuteOpen: false, chuteUnlocked: 0, steering: false, powered: true,
    },
    gains: { x: { kp: 0.8, ki: 0.1, kd: 0.25 }, y: { kp: 0.8, ki: 0.1, kd: 0.25 }, defaults: { kp: 0.8, ki: 0.1, kd: 0.25 }, forgotten: null, sets: [] },
    tests: {
      list: [
        test(0, "baro", "Barometer", "Reads pressure and temperature.", "Sensors"),
        test(1, "imu", "Gyroscope and accelerometer", "Reads both at rest.", "Sensors"),
        test(2, "sd", "Memory card", "Writes a file and reads it back.", "Storage and radio"),
        test(4, "rails", "Supply voltages", "Measures the three rails.", "Power"),
        test(8, "gimbal", "Nozzle sweep", "Moves the nozzle along both axes.", "Actuators", true),
        test(9, "buzzer", "Buzzer", "Plays a tone.", "Actuators", true),
      ],
      running: null, queue: [],
    },
    sd: { files: null, busy: null, transfer: null, error: null },
    recording: { id: "20260114-101500", name: "14 Jan 10:15", seconds: 84, bytes: 151_200, error: null },
    sim: null,
  };
}

/** Objects are merged, everything else is replaced, lists as well. */
function merged<T>(base: T, over: Deep<T> | undefined): T {
  if (over === undefined) return base;
  if (typeof base !== "object" || base === null || Array.isArray(base) || typeof over !== "object" || over === null || Array.isArray(over)) return over as T;
  const result = { ...base } as Record<string, unknown>;
  for (const [key, value] of Object.entries(over)) if (value !== undefined) result[key] = merged(result[key], value as never);
  return result as T;
}

/** A complete state for a test, with what matters to it: `aState({ board: { phase: "ARMED", armed: true } })`. */
export const aState = (overrides: StateOverrides = {}): State => merged(calm(), overrides);

/** Puts a state on the screen as if the station had sent it: `showState(aState())`, then `render(<Page />)`. */
export function showState(state: State | null): State | null {
  heard.anything = heard.link = performance.now();
  useLiveStore.setState({ server: "open", state });
  refreshLiveness();
  return state;
}
