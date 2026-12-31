import { useMemo, useState } from "react";

/** px from the newest row that still count as being there. */
const NEAR = 24;

/** "hand": somebody has pressed Hold. "scroll": somebody has scrolled away from the newest, to read. "look": somebody looks at one of them. */
type Reason = "hand" | "scroll" | "look";

export interface Following<Row> {
  /** The rows to show, oldest first: those that match, up to now or up to where it is held. */
  rows: readonly Row[];
  held: Reason | null;
  /** How many that match have come since it is held. */
  waiting: number;
  hold: (why: Reason) => void;
  follow: () => void;
  /** Tell it about scrolling: how far away the newest row is, px. */
  scrolled: (distance: number) => void;
}

/**
 * A list that grows while somebody reads it. It stands still as soon as they scroll away from the newest row, and goes on when
 * they are back there. What arrives in the meantime is counted, and nothing is lost.
 */
export function useFollow<Row extends { n: number }>(all: readonly Row[], matches: (row: Row) => boolean): Following<Row> {
  const [held, setHeld] = useState<{ rows: readonly Row[]; why: Reason } | null>(null);
  const source = held?.rows ?? all;
  const rows = useMemo(() => source.filter(matches), [source, matches]);
  const waiting = useMemo(() => {
    if (!held) return 0;
    const last = held.rows.at(-1)?.n ?? 0;
    return all.reduce((count, row) => count + Number(row.n > last && matches(row)), 0);
  }, [held, all, matches]);
  const hold = (why: Reason) => setHeld((now) => now ?? { rows: all, why });
  const follow = () => setHeld(null);
  return {
    rows, waiting, hold, follow,
    held: held?.why ?? null,
    scrolled: (distance) => {
      if (!held && distance > NEAR) hold("scroll");
      else if (held?.why === "scroll" && distance <= 1) follow();
    },
  };
}
