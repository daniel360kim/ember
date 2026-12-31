import type { BoardInfo } from "@/api/types";
import { firstAt, type Columns } from "@/live";

export interface Summary {
  /** From the launch until the altitude stopped changing, s. */
  air: number;
  /** Largest climb rate, m/s. */
  fastest: number | null;
  /** Largest tilt on the way up, deg. */
  tilt: number | null;
}

/** Height above where it came to rest, m, from which on it counts as being on the ground. The barometer is about as good as that. */
const DOWN = 1;

/** What the flight was like, once it has landed. The board notices the landing only after some seconds of rest, so the altitudes say when it was. */
export function summaryOf(rows: Columns, phases: BoardInfo["phases"]): Summary | null {
  const began = (phase: string) => phases.find((p) => p.phase === phase)?.t;
  const [launch, landed] = [began("BOOST"), began("LANDED")];
  const [t, altitude, climb, tilt] = ["t", "altitude", "climb", "tilt"].map((name) => rows.column(name));
  if (launch === undefined || landed === undefined || !t || !altitude || !climb || !tilt) return null;
  const top = began("APOGEE") ?? began("DESCENT") ?? landed;
  const [from, to] = [firstAt(t, launch), firstAt(t, landed)];
  let ground = NaN;
  let touched = landed;
  for (let i = Math.min(to, t.length - 1); i >= from; i--) {
    if (Number.isNaN(altitude[i])) continue;
    if (Number.isNaN(ground)) ground = altitude[i]!;
    if (altitude[i]! <= ground + DOWN) continue;
    touched = t[i]!;
    break;
  }
  const most = (values: ArrayLike<number>, end: number) => {
    let max = -Infinity;
    for (let i = from; i < end; i++) if (values[i]! > max) max = values[i]!;
    return max === -Infinity ? null : max;
  };
  return { air: touched - launch, fastest: most(climb, to), tilt: most(tilt, firstAt(t, top)) };
}
