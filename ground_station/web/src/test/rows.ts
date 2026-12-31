import { encodeEmb1 } from "@studio/../mock/emb1";
import { FAST, SLOW, type FastColumn, type SlowColumn } from "../api/types";
import { receive, receiveRows } from "../live/store";

/** A row for `sendRows`: the time and whatever matters. The rest is zero, upright and idle; `null` makes a gap. */
export type FastRow = { t: number } & Partial<Record<FastColumn, number>>;
export type SlowRow = { t: number } & Partial<Record<SlowColumn, number>>;

function encoded(table: "fast" | "slow", session: number, rows: readonly (Record<string, number> | null)[]): ArrayBuffer {
  const names: readonly string[] = table === "fast" ? FAST : SLOW;
  const values = (name: string) => rows.map((row) => (row ? (row[name] ?? (name === "qw" ? 1 : 0)) : NaN));
  return encodeEmb1({ table, session }, Object.fromEntries(names.map((name) => [name, name === "t" ? Float64Array.from(values(name)) : Float32Array.from(values(name))]))).buffer as ArrayBuffer;
}

/** Begins a session, as after connecting: `startSession()`, then `sendRows("fast", [{ t: 0, altitude: 1 }])`. */
export function startSession(session = 1): void {
  receive({ type: "session", session, started: "2026-01-14T10:15:00Z" });
}

/** Rows as they come over the socket. */
export function sendRows(table: "fast", rows: readonly (FastRow | null)[], session?: number): void;
export function sendRows(table: "slow", rows: readonly (SlowRow | null)[], session?: number): void;
export function sendRows(table: "fast" | "slow", rows: readonly (Record<string, number> | null)[], session = 1): void {
  receiveRows(encoded(table, session, rows));
}
