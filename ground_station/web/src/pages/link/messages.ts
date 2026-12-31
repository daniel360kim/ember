import type { FrameRow } from "@/api/types";
import { wallClock } from "./events";

/** What the messages of docs/protocol.md are for. */
export const ABOUT: Record<string, string> = {
  TELEM_FAST: "Attitude, altitude, nozzle and phase, 50 times a second",
  TELEM_IMU: "Acceleration, together with TELEM_FAST",
  TELEM_STATUS: "Voltages, temperature, main loop and log, once a second",
  TELEM_SERVO: "Angles that the servos are told, ten times a second",
  CMD_PING: "Asks for an answer, to measure the round trip. The station sends it every two seconds",
  CMD_ARM: "Arms the board",
  CMD_DISARM: "Disarms the board",
  CMD_DEPLOY_TEST: "Releases the parachute servo and stows it after three seconds",
  CMD_STATUS_REQ: "Asks for TELEM_STATUS now",
  CMD_PID_SET: "Sets the gains of one axis",
  CMD_PID_GET: "Asks for the gains of one axis",
  CMD_SERVO_TEST: "Moves one servo",
  CMD_GIMBAL_JOG: "Moves the nozzle",
  CMD_ALT_ZERO: "Sets the altitude to zero and measures the gyro at rest",
  CMD_TELEM_RATE: "Sets how often the board sends over the radio",
  CMD_LOG_LIST: "Asks for the list of logs on the SD card",
  CMD_LOG_READ: "Asks for one log from the SD card",
  CMD_TEST_RUN: "Starts a self test",
  CMD_TEST_LIST: "Asks which self tests there are",
  CMD_CAL_GET: "Asks for the calibration of one servo",
  CMD_CAL_SET: "Saves the calibration of one servo",
  CMD_SERVO_RAW: "Holds one servo at an angle, past the calibration",
  CMD_MOUNT_GET: "Asks for the kind of nozzle mount",
  CMD_MOUNT_SET: "Saves the kind of nozzle mount",
  ACK: "The answer to every command: whether the board accepts it",
  PID_GAINS: "The gains of one axis",
  LOG_INFO: "One log on the SD card",
  LOG_CHUNK: "A piece of a log",
  LOG_END: "The end of a log, with its checksum",
  TEST_RESULT: "How a self test went",
  CAL_DATA: "The calibration of one servo",
  MOUNT_DATA: "The kind of nozzle mount",
};

/** What goes over the cable all the time, whether or not anybody does something: telemetry, and the pings of the station. */
export const isPeriodic = ({ type, text }: FrameRow): boolean => type.startsWith("TELEM_") || type === "CMD_PING" || (type === "ACK" && text.startsWith("PING:"));

/** An answer that says no: "ARM: BAD_STATE", "test 1: FAIL ...". */
export const isRefusal = ({ type, text }: FrameRow): boolean => (type === "ACK" && !text.endsWith(": OK")) || (type === "TEST_RESULT" && / FAIL\b/.test(text));

export type Direction = "both" | FrameRow["direction"];
/** "commands" is everything that is not periodic, "all" is everything; otherwise the name of one type. */
export type Shown = "commands" | "all" | (string & {});

export const messageMatcher = (shown: Shown, direction: Direction) => (frame: FrameRow): boolean =>
  (direction === "both" || frame.direction === direction) && (shown === "all" || (shown === "commands" ? !isPeriodic(frame) : frame.type === shown));

export interface Bytes {
  name: string;
  hex: string;
}

/** Which byte of a message is what. All of them have the same frame: start, length, type, version, contents, checksum. */
export function anatomy(hex: string): Bytes[] {
  const bytes = hex.split(" ");
  const part = (name: string, from: number, to?: number): Bytes => ({ name, hex: bytes.slice(from, to).join(" ") });
  return [part("Start", 0, 2), part("Length", 2, 3), part("Type", 3, 4), part("Version", 4, 5), part("Contents", 5, -2), part("Checksum", -2)].filter((p) => p.hex);
}

export const messagesAsText = (frames: readonly FrameRow[]): string =>
  frames.map((f) => `${wallClock(f.at, true)}  ${f.direction === "in" ? "from board" : "to board  "}  ${f.type.padEnd(15)}  ${f.text}  [${f.hex}]\n`).join("");
