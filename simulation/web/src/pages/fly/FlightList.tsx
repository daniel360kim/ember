import type { Outcome, RunInfo } from "../../api/types";
import { RunList } from "../../domain/RunList";
import { formatNumber } from "../../lib/format";
import { Badge, StatusDot } from "../../ui";
import { OUTCOMES } from "./batch/batch";
import { isBatch, refText, type FlightRef } from "./data";

/** Flights of this workspace, to open or to lay over the one on screen. `open`: that one; null while there is none. */
export function FlightList({ open, run }: { open: FlightRef | null; run: string | null }) {
  return (
    <RunList
      kind="flight" noun="flight" empty="None yet. Every flight is kept here with its settings, to look at again and to compare."
      selected={run} main={open && refText(open)} result={resultText} badge={(info) => isBatch(info) && <Badge>{info.summary.flights as number}</Badge>}
    />
  );
}

interface Summary {
  outcome?: Outcome;
  apogee?: number;
  /** Of a batch. */
  success_rate?: number;
  spread?: Record<string, { p50: number }>;
}

function resultText({ summary }: RunInfo) {
  const { outcome, apogee, success_rate: rate, spread } = summary as Summary;
  const metres = (height: number | undefined, what = "") => (height === undefined ? "" : `${what}${formatNumber(height, 3)} m`);
  if (rate !== undefined) return [`${formatNumber(100 * rate, 3)} % landed`, metres(spread?.apogee?.p50, "median ")].filter(Boolean).join(", ");
  const top = metres(apogee);
  const known = outcome && OUTCOMES[outcome];
  if (!known || outcome === "landed") return top;
  return (
    <>
      <StatusDot tone={known.tone}>{known.label}</StatusDot> {top}
    </>
  );
}
