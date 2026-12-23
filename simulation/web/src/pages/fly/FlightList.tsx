import { useState } from "react";
import type { Outcome, RunInfo } from "../../api/types";
import { href } from "../../app/router";
import { RunStatusLabel } from "../../domain/run";
import { cx } from "../../lib/dom";
import { formatAgo, formatNumber, plural } from "../../lib/format";
import { score } from "../../lib/search";
import { isActive, useRuns } from "../../state/runs";
import { Badge, Checkbox, Progress, SearchField, StatusDot, tip } from "../../ui";
import { OUTCOMES } from "./batch/batch";
import { isBatch, MAIN_COLOR, otherColors, refText, useOverlay, type FlightRef } from "./data";
import styles from "./fly.module.css";

/** Shown at once; older flights are found by their name. */
const RECENT = 60;
/** From this many on there is a filter. */
const MANY = 8;

/** Flights of this workspace, to open or to lay over the one on screen. `open`: that one; null while there is none. */
export function FlightList({ open, run }: { open: FlightRef | null; run: string | null }) {
  const runs = useRuns("flight");
  const [text, setText] = useState("");
  const { slots, lay } = useOverlay();
  const colors = otherColors(slots);
  const shown = runs.filter((r) => score(r.name, text) > 0);
  if (runs.length === 0) return <p className={styles.nothing}>None yet. Every flight is kept here with its settings, to look at again and to compare.</p>;
  return (
    <div className={styles.list}>
      {open && runs.length > 1 && <p className={styles.nothing}>Tick flights to lay them over the one on screen.</p>}
      {runs.length > MANY && (
        <div className={styles.filter}>
          <SearchField size="sm" value={text} onChange={setText} placeholder="Filter by name" aria-label="Filter flights by name" />
        </div>
      )}
      <ul>
        {shown.slice(0, RECENT).map((info) => {
          const main = open !== null && refText(open) === info.id;
          return <Row key={info.id} info={info} color={main ? MAIN_COLOR : colors.get(info.id)} selected={run === info.id} comparing={open !== null} onCompare={main ? null : (on) => lay(info.id, on)} />;
        })}
      </ul>
      {shown.length > RECENT && <p className={styles.nothing}>{plural(shown.length - RECENT, "older flight")}. Type a part of the name to find them.</p>}
      {shown.length === 0 && <p className={styles.nothing}>No flight has this name.</p>}
    </div>
  );
}

interface RowProps {
  info: RunInfo;
  /** While it is drawn. */
  color: string | undefined;
  selected: boolean;
  /** There is a flight on screen to compare others with. */
  comparing: boolean;
  /** Null for that flight itself. */
  onCompare: ((on: boolean) => void) | null;
}

function Row({ info, color, selected, comparing, onCompare }: RowProps) {
  const finished = !isActive(info) && info.status !== "failed" && Object.keys(info.summary).length > 0;
  return (
    <li className={styles.flight} data-selected={selected || undefined} data-comparing={comparing || undefined}>
      {comparing && <Checkbox hideLabel label={`Compare with ${info.name}`} checked={color !== undefined} disabled={!onCompare || !finished} onChange={(on) => onCompare?.(on)} />}
      <a href={href("fly", [info.id])} aria-current={selected ? "page" : undefined}>
        {comparing && <span className={styles.dotKey} style={{ background: color }} />}
        <span className="truncate" {...tip(info.name)}>{info.name}</span>
        <span className={cx("truncate", styles.flightResult)}>{finished ? resultText(info.summary) : isActive(info) ? info.progress_text || "Waiting" : info.status === "failed" ? "Could not be computed" : "Stopped"}</span>
      </a>
      <span className={styles.flightState}>
        {info.status === "running" ? (
          <span className={styles.flightProgress}>
            <Progress value={info.progress} label={`Progress of ${info.name}`} />
          </span>
        ) : isActive(info) || info.status === "failed" ? (
          <RunStatusLabel run={info} />
        ) : (
          <>
            {isBatch(info) && <Badge>{info.summary.flights as number}</Badge>}
            <time dateTime={info.created}>{formatAgo(info.created)}</time>
          </>
        )}
      </span>
    </li>
  );
}

function resultText(summary: RunInfo["summary"]) {
  const { outcome, apogee, success_rate: rate } = summary as { outcome?: Outcome; apogee?: number; success_rate?: number };
  const top = apogee === undefined ? "" : `${formatNumber(apogee, 3)} m`;
  if (rate !== undefined) return [`${formatNumber(100 * rate, 3)} % landed`, top].filter(Boolean).join(", ");
  const known = outcome && OUTCOMES[outcome];
  if (!known || outcome === "landed") return top;
  return (
    <>
      <StatusDot tone={known.tone}>{known.label}</StatusDot> {top}
    </>
  );
}
