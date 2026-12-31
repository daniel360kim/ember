import type { Phase } from "@/api/types";
import { inFlight } from "@/domain/phases";
import type { Columns } from "@/live";

export interface PhaseStart {
  phase: Phase;
  t: number;
}

/** One flight within a file, from the last time on the ground before it until the board began anew. Times are those of the file. */
export interface Leg {
  phases: PhaseStart[];
  /** Null when nothing flew. */
  launch: number | null;
  start: number;
  end: number;
}

/**
 * The flights in a file. A recording lasts as long as the connection, so it can hold several, and arming without a launch before
 * and between them. One in which nothing flew is a single leg.
 */
export function legsOf(phases: readonly PhaseStart[], end: number): Leg[] {
  const legs: Leg[] = [];
  let current: PhaseStart[] = [];
  const finish = (at: number) => {
    const launch = current.find((p) => inFlight(p.phase));
    if (launch) legs.push({ phases: current, launch: launch.t, start: current[0]!.t, end: at });
  };
  for (const phase of phases) {
    if (phase.phase === "IDLE" || phase.phase === "ERROR") {
      finish(phase.t);
      current = [];
    }
    current.push(phase);
  }
  finish(end);
  return legs.length > 0 ? legs : [{ phases: [...phases], launch: null, start: phases[0]?.t ?? 0, end }];
}

/** A flight that is looked at: its rows and its phases, both on a clock that starts with the launch when there was one. */
export interface Flown {
  rows: Columns;
  phases: PhaseStart[];
  launched: boolean;
  /** Of the leg. */
  start: number;
  end: number;
  /** Of the whole file. */
  first: number;
  last: number;
}

/** Puts the launch at zero. */
export function flownOf(rows: Columns, leg: Leg): Flown {
  const zero = leg.launch ?? 0;
  const times = Float64Array.from(rows.column("t") ?? [], (t) => t - zero);
  return {
    rows: { length: rows.length, column: (name) => (name === "t" ? times : rows.column(name)) },
    phases: leg.phases.map((p) => ({ phase: p.phase, t: p.t - zero })),
    launched: leg.launch !== null,
    start: leg.start - zero,
    end: leg.end - zero,
    first: times[0] ?? 0,
    last: times.at(-1) ?? 0,
  };
}

/** When a phase began, or null when nothing was heard of it. */
export const beganAt = (phases: readonly PhaseStart[], ...wanted: Phase[]): number | null => phases.find((p) => wanted.includes(p.phase))?.t ?? null;

export type Part = "burn" | "climb" | "flight" | "all";

export interface PartOption {
  value: Part;
  label: string;
  hint: string;
  range: [number, number];
}

/** What can be looked at on its own. The time on the pad is usually longer than the flight. */
export function partsOf(flown: Flown): PartOption[] {
  const { phases, first, last } = flown;
  const all: PartOption = { value: "all", label: "All", hint: "The whole file", range: [first, last] };
  if (!flown.launched) return [all];
  const within = (from: number, to: number): [number, number] => [Math.max(from, first), Math.min(to, last)];
  const burnout = beganAt(phases, "COAST", "APOGEE", "DESCENT", "LANDED");
  const top = beganAt(phases, "APOGEE", "DESCENT", "LANDED");
  const landed = beganAt(phases, "LANDED");
  return [
    ...(burnout !== null ? [{ value: "burn" as const, label: "Burn", hint: "While the motor burns and the nozzle steers", range: within(-0.5, burnout + 0.5) }] : []),
    ...(top !== null ? [{ value: "climb" as const, label: "Climb", hint: "From the launch to the highest point", range: within(-0.5, top + 1) }] : []),
    { value: "flight", label: "Flight", hint: "From the launch to the landing", range: within(-2, landed === null ? flown.end : landed + 2) },
    all,
  ];
}
