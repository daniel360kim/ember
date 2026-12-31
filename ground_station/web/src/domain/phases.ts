import type { Tone } from "@studio/ui";
import type { Phase } from "../api/types";

export interface PhaseInfo {
  /** As it is shown: "Armed". */
  word: string;
  /** Orange is for the burning motor, blue for the rest of the flight. */
  tone: Tone;
  /** What it means, for a tooltip. */
  about: string;
}

export const PHASES: Record<Phase, PhaseInfo> = {
  IDLE: { word: "Idle", tone: "neutral", about: "On the ground and safe. The flight computer does not look for a launch." },
  ARMED: { word: "Armed", tone: "warn", about: "The flight computer waits for the launch. It will steer, and release the parachute." },
  BOOST: { word: "Boost", tone: "ember", about: "The motor burns and the nozzle steers." },
  COAST: { word: "Coast", tone: "accent", about: "The motor has burned out and the rocket still climbs." },
  APOGEE: { word: "Apogee", tone: "accent", about: "The highest point. The parachute is released here." },
  DESCENT: { word: "Descent", tone: "accent", about: "On the way down." },
  LANDED: { word: "Landed", tone: "ok", about: "Back on the ground. Disarm before you go near it." },
  ERROR: { word: "Error", tone: "danger", about: "The flight computer has found a fault and will not fly." },
};

/** The phases of a flight in their order. */
export const FLIGHT_PHASES: readonly Phase[] = ["IDLE", "ARMED", "BOOST", "COAST", "APOGEE", "DESCENT", "LANDED"];

/** From the first motion to the landing. */
export const inFlight = (phase: Phase | null): boolean => phase === "BOOST" || phase === "COAST" || phase === "APOGEE" || phase === "DESCENT";

/** From arming on, until somebody disarms it. */
export const isHot = (phase: Phase | null): boolean => phase === "ARMED" || phase === "LANDED" || inFlight(phase);

/** The tables have the phase as a number. NaN, in a gap, is no phase. */
const CODES: readonly Phase[] = ["IDLE", "ARMED", "BOOST", "COAST", "APOGEE", "DESCENT", "LANDED", "ERROR"];
export const phaseOf = (code: number | null | undefined): Phase | null => (code === null || code === undefined ? null : (CODES[code] ?? null));
export const phaseCode = (phase: Phase): number => CODES.indexOf(phase);

/** Colours of tones for a canvas or a style attribute. */
export const toneColor = (tone: Tone): string => (tone === "neutral" ? "var(--text-dim)" : `var(--${tone})`);
