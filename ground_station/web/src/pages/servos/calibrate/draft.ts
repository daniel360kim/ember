import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { ChuteServo, MountKind, NozzleServo, Servos } from "@/api/types";
import { chuteLimits, proposedLimits, RELEASED_FIRMWARE, WHOLE, type Axis, type NozzleServoName, type Numbers, type Seen } from "./arithmetic";

/** What was typed to measure the travel, so that it is still there after a look at something else. */
export interface TravelNotes {
  /** Servo degrees to each side. */
  by: number;
  method: "gauge" | "ruler";
  /** deg, on the gauge. */
  straight: number;
  one: number | null;
  other: number | null;
  /** m, on the ruler. */
  distance: number | null;
  length: number | null;
}

/** Of one servo of the nozzle, only what has been worked out here. The rest is as the board has it. */
export interface ServoDraft {
  /** Where it was put on the way to a center that nobody has confirmed yet. After this the center on the board counts no longer. */
  trying?: number;
  /** Of the rotation: where the servo was put so that the teeth of the horn fit while a key holds the mount. */
  horn?: number;
  center?: number;
  ratio?: number;
  /** Only with firmware that keeps no calibration. Otherwise a changed direction is saved at once. */
  sign?: 1 | -1;
  /** Set where something touched. Otherwise they follow from center and ratio. */
  low?: number;
  high?: number;
  travel?: TravelNotes;
  /** For the ratio of the rotation: the servo angle, and how far that is as seen on the rocket. */
  turned?: { angle: number | null; seen: number };
}

export interface ChuteDraft {
  stowed?: number;
  /** Where the parachute was seen to let go. */
  letsGo?: number;
  released?: number;
}

export interface Draft {
  /** The step that was open last. */
  step?: string;
  j6: ServoDraft;
  j7: ServoDraft;
  chute: ChuteDraft;
  /** What the nozzle was seen to do in the steering check. */
  seen: Partial<Record<Axis, Seen>>;
  /** The numbers of the board when this began. */
  before?: Pick<Servos, "j6" | "j7" | "chute">;
}

export const EMPTY: Draft = { j6: {}, j7: {}, chute: {}, seen: {} };

interface Drafts {
  drafts: Record<string, Draft>;
  change: (key: string, part: Partial<Draft>) => void;
  forget: (key: string) => void;
}

/** Calibrations that are not finished yet, kept in this browser. Nothing in here is on the board. */
export const useDrafts = create<Drafts>()(
  persist(
    (set) => ({
      drafts: {},
      change: (key, part) => set(({ drafts }) => ({ drafts: { ...drafts, [key]: { ...(drafts[key] ?? EMPTY), ...part } } })),
      forget: (key) => set(({ drafts }) => ({ drafts: Object.fromEntries(Object.entries(drafts).filter(([other]) => other !== key)) })),
    }),
    { name: "ember-gs-calibration", partialize: ({ drafts }) => ({ drafts }) },
  ),
);

/** Whether the center or the ratio of a servo can be relied on: worked out here, or saved on the board earlier. */
export const isKnown = (name: "center" | "ratio", board: NozzleServo, draft: ServoDraft): boolean =>
  draft[name] !== undefined || (board.saved && !(name === "center" && draft.trying !== undefined));

/** The numbers of a servo as they would be saved now. */
export function numbersOf(kind: MountKind, servo: NozzleServoName, board: NozzleServo, draft: ServoDraft, limit: number, storable = true): Numbers {
  const center = draft.center ?? draft.trying ?? board.center;
  const ratio = draft.ratio ?? board.ratio;
  const measured = draft.center !== undefined || draft.trying !== undefined || draft.ratio !== undefined;
  // The rotation of a polar mount may go as far as it can. For the others the limits follow from what the nozzle needs.
  const own = (kind === "polar" && servo === "j6") || (board.saved && !measured);
  const [low, high] = own ? [board.low, board.high] : proposedLimits(center, ratio, limit, storable ? WHOLE : RELEASED_FIRMWARE);
  return { center, ratio, sign: draft.sign ?? board.sign, low: draft.low ?? low, high: draft.high ?? high };
}

export type ChuteNumbers = Omit<ChuteServo, "saved" | "calibrated">;

export function chuteNumbersOf(board: ChuteServo, { stowed = board.stowed, released = board.released }: ChuteDraft): ChuteNumbers {
  const same = stowed === board.stowed && released === board.released;
  const [low, high] = same && board.saved ? [board.low, board.high] : chuteLimits(stowed, released);
  return { stowed, released, low, high };
}

/** The board rounds to hundredths. */
const SAME = 0.011;

/** The names of the numbers in which two calibrations differ. */
export const changes = <T extends object>(from: T, to: Partial<T>): (keyof T)[] =>
  (Object.keys(to) as (keyof T)[]).filter((name) => Math.abs(Number(to[name]) - Number(from[name])) > SAME);
