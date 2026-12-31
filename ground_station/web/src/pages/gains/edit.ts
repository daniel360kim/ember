import { create } from "zustand";
import { equal } from "@studio/lib/equal";
import type { Gains, GainsInfo } from "@/api/types";

export type Axis = "x" | "y";
export type Axes = Record<Axis, Gains>;
export const GAINS = ["kp", "ki", "kd"] as const;
export type GainName = (typeof GAINS)[number];

interface Edit {
  /** New gains by axis; null where the fields follow the board. */
  draft: Record<Axis, Gains | null>;
  /** Both axes get what is typed for one. Null until somebody chooses: then it depends on whether they are the same. */
  linked: boolean | null;
  /** Counts how often all fields were set at once. They start anew then, without leftovers of typing. */
  round: number;
}

const FOLLOW: Edit["draft"] = { x: null, y: null };

/** The edit outlives a visit to another page. */
export const useEdit = create<Edit>()((): Edit => ({ draft: FOLLOW, linked: null, round: 0 }));

/** What the board has, or null as long as a part of it is not known. */
export const onBoard = ({ x, y }: Pick<GainsInfo, "x" | "y">): Axes | null => (x && y ? { x, y } : null);

/** What the fields show. */
export const wantedOf = (board: Axes, draft: Edit["draft"]): Axes => ({ x: draft.x ?? board.x, y: draft.y ?? board.y });

/** The axes that are not as on the board, for `write_gains`. */
export const changesOf = (board: Axes, wanted: Axes): Partial<Axes> => ({
  ...(!equal(board.x, wanted.x) && { x: wanted.x }),
  ...(!equal(board.y, wanted.y) && { y: wanted.y }),
});

export const isLinked = (wanted: Axes, linked: boolean | null): boolean => linked ?? equal(wanted.x, wanted.y);

/** An axis that is as on the board follows it again. */
const draftOf = (board: Axes, wanted: Axes): Edit["draft"] => ({ x: null, y: null, ...changesOf(board, wanted) });

export function setGain(board: Axes, axis: Axis, name: GainName, value: number): void {
  useEdit.setState(({ draft, linked }) => {
    const wanted = wantedOf(board, draft);
    const both = isLinked(wanted, linked);
    const next = { ...wanted[axis], [name]: value };
    return { draft: draftOf(board, both ? { x: next, y: next } : { ...wanted, [axis]: next }), linked: both };
  });
}

/** Turning it on gives y the gains of x. */
export function link(board: Axes, linked: boolean): void {
  useEdit.setState(({ draft, round }) => {
    const { x, y } = wantedOf(board, draft);
    return { linked, round: round + 1, draft: draftOf(board, { x, y: linked ? x : y }) };
  });
}

/** Puts gains into the fields; nothing is written yet. */
export function load(board: Axes, { x, y }: Axes): void {
  useEdit.setState(({ round }) => ({ draft: draftOf(board, { x, y }), linked: equal(x, y), round: round + 1 }));
}

/** Back to what the board has. */
export function revert(): void {
  useEdit.setState(({ round }) => ({ draft: FOLLOW, linked: null, round: round + 1 }));
}

export const sameOnBoth = (axes: Axes, gains: Gains): boolean => equal(axes.x, gains) && equal(axes.y, gains);

/** The name of the set that has these gains. */
export const nameOf = (axes: Axes, sets: GainsInfo["sets"]): string | null => sets.find((s) => equal(s.x, axes.x) && equal(s.y, axes.y))?.name ?? null;

/** Digits as they were typed: "0.8". */
export const gainText = (value: number): string => String(Number(value.toPrecision(6)));
export const gainsText = (gains: Gains): string => GAINS.map((name) => `${name} ${gainText(gains[name])}`).join("  ");
