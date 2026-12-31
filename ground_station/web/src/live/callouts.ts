import type { BatteryState, Phase, State } from "../api/types";
import type { Liveness } from "./liveness";

/** What a callout can be about. */
export interface Moment {
  phase: Phase | null;
  deployed: boolean;
  highest: number | null;
  battery: BatteryState | null;
  /** The link has been silent for so long that it is worth a word. */
  silent: boolean;
}

/** A radio link stutters; only a longer silence, s, is called out. */
const SILENT_AFTER = 3;

export function momentOf(state: State, { state: link, age }: Liveness): Moment {
  const { phase, deployed, highest, battery } = state.board;
  return { phase, deployed, highest, battery: battery?.state ?? null, silent: link === "lost" || link === "off" || (link === "stale" && (age ?? 0) >= SILENT_AFTER) };
}

const meters = (height: number): string => `${Math.round(height)} ${Math.round(height) === 1 ? "meter" : "meters"}`;

function phaseCallout(before: Phase | null, { phase, highest }: Moment): string | null {
  if (before === null || phase === null || phase === before) return null;
  switch (phase) {
    case "IDLE":
      return before === "ARMED" ? "Disarmed" : null;
    case "ARMED":
      return "Armed";
    case "BOOST":
      return "Launch";
    case "COAST":
      return "Motor burned out";
    case "APOGEE":
      return highest === null ? "Apogee" : `Apogee, ${meters(highest)}`;
    case "DESCENT":
      // Frames get lost: this one tells what the one before should have.
      return before === "APOGEE" ? null : highest === null ? "Apogee" : `Apogee, ${meters(highest)}`;
    case "LANDED":
      return "Landed";
    case "ERROR":
      return "Flight computer error";
  }
}

/** Only a battery that gets worse is worth a word. */
const WORSE = { none: 0, unmeasured: 0, ok: 0, low: 1, empty: 2 } as const;

function batteryCallout(before: Moment["battery"], now: Moment["battery"]): string | null {
  if (before === null || now === null || WORSE[now] <= WORSE[before]) return null;
  return now === "empty" ? "Battery empty" : "Battery low";
}

/** What to compare the next moment with. While nothing is heard, what was known last still counts. */
export const remembered = (before: Moment | null, now: Moment): Moment => (now.silent && before ? { ...before, silent: true } : now);

/** What to say when one moment has become another. Nothing about what was so from the start. */
export function calloutsBetween(before: Moment | null, now: Moment): string[] {
  if (!before) return [];
  if (now.silent) return before.silent ? [] : ["Link lost"];
  return [
    before.silent ? "Link back" : null,
    phaseCallout(before.phase, now),
    now.deployed && !before.deployed && now.phase !== null ? "Parachute released" : null,
    batteryCallout(before.battery, now.battery),
  ].filter((text) => text !== null);
}
