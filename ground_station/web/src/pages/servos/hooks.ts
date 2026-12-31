import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useLatest } from "@studio/lib/dom";
import type { ChuteServo, NozzleServo, ServoName, Servos } from "@/api/types";
import { useCommand, useLive, type CommandState } from "@/live";

/** What can be edited of a servo. */
export type Numbers = Omit<NozzleServo, "saved" | "calibrated"> | Omit<ChuteServo, "saved" | "calibrated">;

const same = (a: unknown, b: unknown): boolean => a === b || (typeof a === "number" && typeof b === "number" && Math.abs(a - b) < 0.0005);

export interface Draft<N> {
  /** The numbers of the board with what has been edited here. */
  now: N;
  saved: N;
  /** Only what differs from the board, to be saved. Null when nothing does. */
  changes: Partial<N> | null;
  edit: (changes: Partial<N>) => void;
  undo: () => void;
}

/** Edits to the numbers of one servo that are not on the board yet. They are over once the board has the same numbers. */
export function useDraft<N extends Numbers>(saved: N): Draft<N> {
  const [edits, setEdits] = useState<Partial<N>>({});
  const changes = useMemo(() => {
    const entries = Object.entries(edits).filter(([key, value]) => !same(value, saved[key as keyof N]));
    return entries.length ? (Object.fromEntries(entries) as Partial<N>) : null;
  }, [edits, saved]);
  useEffect(() => {
    if (!changes) setEdits((e) => (Object.keys(e).length ? {} : e));
  }, [changes]);
  return {
    now: { ...saved, ...edits },
    saved,
    changes,
    edit: useCallback((more) => setEdits((e) => ({ ...e, ...more })), []),
    undo: useCallback(() => setEdits({}), []),
  };
}

/** Sends one value at a time and always the last one: a held key makes steps faster than a board may answer. */
export function useInTurn<T>(send: (value: T) => Promise<unknown>): (value: T) => void {
  const latest = useLatest(send);
  const turn = useRef<{ busy: boolean; next: { value: T } | null }>({ busy: false, next: null });
  return useCallback(
    (value) => {
      const state = turn.current;
      state.next = { value };
      if (state.busy) return;
      state.busy = true;
      void (async () => {
        while (state.next) {
          const now = state.next;
          state.next = null;
          await latest.current(now.value);
        }
        state.busy = false;
      })();
    },
    [latest],
  );
}

/** For this long after it was asked for, an angle counts as where the servo stands, although the telemetry does not say so yet, ms. */
const AHEAD = 1000;

export interface Hold {
  hold: (angle: number) => void;
  /** Where the servo stands now, for "Set here". */
  here: () => number | null;
  refusal: string | null;
  /** Why the last move did not work, for a few seconds. */
  failure: string | null;
}

/** Moves one servo to angles of its own. */
export function useHold(servo: ServoName): Hold {
  const command: CommandState = useCommand("servo_hold");
  const angle = useLive((s) => s.servos.angle[servo]);
  const asked = useRef<{ angle: number; at: number } | null>(null);
  const send = useInTurn(async (wanted: number) => {
    const { ok } = await command.run({ servo, angle: wanted });
    if (!ok) asked.current = null;
  });
  return {
    hold: (wanted) => {
      asked.current = { angle: wanted, at: performance.now() };
      send(wanted);
    },
    here: () => (asked.current && performance.now() - asked.current.at < AHEAD ? asked.current.angle : angle),
    refusal: command.refusal,
    failure: command.result?.ok === false ? command.result.message : null,
  };
}

/** Everything about the servos. Only for what is shown once the station has spoken. */
export const useServos = (): Servos => useLive((s) => s.servos)!;
