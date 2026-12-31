import { useCallback, useEffect, useRef, useSyncExternalStore } from "react";
import { equal } from "@studio/lib/equal";
import type { BoardInfo, EventRow, FastColumn, FrameRow, LinkInfo, SimInfo, SlowColumn, State } from "../api/types";
import type { Log } from "./log";
import { events, frames, tables, useLiveStore, watchFrames } from "./store";
import type { Table } from "./table";

/** Keeps handing out the same object while what is selected is equal, so that the component renders only on a change. */
function useKept<S, T>(select: (source: S) => T): (source: S) => T {
  const kept = useRef<{ value: T } | null>(null);
  return (source) => {
    const next = select(source);
    if (kept.current && equal(kept.current.value, next)) return kept.current.value;
    kept.current = { value: next };
    return next;
  };
}

/** Part of what the station says: `useLive((s) => s.checks.fail)`. Null until it has spoken. */
export function useLive<T>(select: (state: State) => T): T | null {
  return useLiveStore(useKept((s) => (s.state ? select(s.state) : null)));
}

/** Part of what the board says: `useBoard((b) => b.phase)`. */
export const useBoard = <T>(select: (board: BoardInfo) => T): T | null => useLive((s) => select(s.board));

/** Part of the link: `useLink((l) => l.source)`. Whether it is live is a matter for `useStaleness`. */
export const useLink = <T>(select: (link: LinkInfo) => T): T | null => useLive((s) => select(s.link));

/** The simulated board and what stands around it; null with a real one. */
export const useSim = (): SimInfo | null => useLive((s) => s.sim);

const DEFAULT_RATE = 10;

/**
 * Something about the newest row of a table: `useNewest("fast", (row) => row.altitude)`. Looks at most `hz` times a
 * second and renders only when the result is another one. Null while there are no rows.
 */
export function useNewest<T>(table: "fast", select: (row: Record<FastColumn, number>) => T, hz?: number): T | null;
export function useNewest<T>(table: "slow", select: (row: Record<SlowColumn, number>) => T, hz?: number): T | null;
export function useNewest<T>(name: "fast" | "slow", select: (row: never) => T, hz = DEFAULT_RATE): T | null {
  const table: Table = tables[name];
  const kept = useKept((row: Record<string, number> | null) => (row ? select(row as never) : null));
  return useSyncExternalStore(table.pulse.at(hz), () => kept(table.row));
}

/** Renders again when rows have arrived, at most `hz` times a second. Returns the version of the table, for memos over its columns. */
export function useTableVersion(name: "fast" | "slow", hz = 15): number {
  const table: Table = tables[name];
  return useSyncExternalStore(table.pulse.at(hz), () => table.version);
}

const useLog = <Row extends { n: number }>(log: Log<Row>, hz: number): readonly Row[] => useSyncExternalStore(log.pulse.at(hz), () => log.rows);

/** What has happened, oldest first: the last 2000. */
export const useEvents = (hz = 5): readonly EventRow[] => useLog(events, hz);

/** Raw frames, oldest first: the last 5000. They are sent only while a component uses this and `on` is true. */
export function useFrames(on = true, hz = 5): readonly FrameRow[] {
  useEffect(() => (on ? watchFrames() : undefined), [on]);
  return useLog(frames, hz);
}

/** Calls back with every change of the state, without rendering. */
export function useStateChanges(listener: (now: State | null, before: State | null) => void): void {
  const latest = useRef(listener);
  useEffect(() => void (latest.current = listener));
  const subscribe = useCallback(() => useLiveStore.subscribe((s, before) => s.state !== before.state && latest.current(s.state, before.state)), []);
  useEffect(subscribe, [subscribe]);
}
