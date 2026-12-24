import { useState, type ReactNode } from "react";
import type { RunInfo, RunKind } from "../api/types";
import { href, type PageId } from "../app/router";
import { cx } from "../lib/dom";
import { formatAgo, plural } from "../lib/format";
import { score } from "../lib/search";
import { isActive, useRuns } from "../state/runs";
import { Checkbox, Progress, SearchField, tip } from "../ui";
import { MAIN_COLOR, otherColors, useOverlay } from "./overlay";
import { ofSeveralVehicles, runKind, RunStatusLabel } from "./run";
import styles from "./runlist.module.css";

/** Shown at once; older ones are found by their name. */
const RECENT = 60;
/** From this many on there is a filter. */
const MANY = 8;

interface RunListProps {
  kind: RunKind;
  /** What such a run is called: "flight". */
  noun: string;
  /** Explains a list without any. */
  empty: string;
  /** The run on screen. */
  selected: string | null;
  /** What on the screen others can be laid over: a run, or a part of one that is not in the list. Null while there is no such thing. */
  main: string | null;
  /** Result of a run that has one, in a few words. */
  result: (run: RunInfo) => ReactNode;
  /** What stands before its date. */
  badge?: (run: RunInfo) => ReactNode;
  /** There are results while a run is at work, enough to compare it, and they are good even if it fails later. */
  live?: boolean;
  /** Where a click leads, if not to the page of its kind. */
  page?: PageId;
}

/** Runs of one kind in this workspace, to open or to lay over the one on screen. */
export function RunList({ kind, noun, empty, selected, main, result, badge, live = false, page }: RunListProps) {
  const runs = useRuns(kind);
  const [text, setText] = useState("");
  const { slots, lay } = useOverlay();
  const colors = otherColors(slots);
  const several = ofSeveralVehicles(runs);
  const shown = runs.filter((r) => score(`${r.name} ${r.vehicle ?? ""}`, text) > 0);
  if (runs.length === 0) return <p className={styles.note}>{empty}</p>;
  return (
    <div className={styles.list}>
      {main && runs.length > 1 && <p className={styles.note}>Tick {noun}s to lay them over the one on screen.</p>}
      {runs.length > MANY && (
        <div className={styles.filter}>
          <SearchField size="sm" value={text} onChange={setText} placeholder={several ? "Filter by name or vehicle" : "Filter by name"} aria-label={`Filter ${noun}s`} />
        </div>
      )}
      <ul>
        {shown.slice(0, RECENT).map((run) => {
          const isMain = main === run.id;
          return (
            <Row
              key={run.id} run={run} vehicle={several ? run.vehicle : null} color={isMain ? MAIN_COLOR : colors.get(run.id)} selected={selected === run.id} comparing={main !== null}
              onCompare={isMain || !hasResult(run, live) || (isActive(run) && !live) ? null : (on) => lay(run.id, on)} result={result} badge={badge} live={live} page={page}
            />
          );
        })}
      </ul>
      {shown.length > RECENT && <p className={styles.note}>{plural(shown.length - RECENT, `older ${noun}`)}. Type a part of the name to find them.</p>}
      {shown.length === 0 && <p className={styles.note}>No {noun} has this name.</p>}
    </div>
  );
}

const hasResult = (run: RunInfo, live: boolean): boolean => (live || run.status !== "failed") && Object.keys(run.summary).length > 0;

interface RowProps extends Pick<RunListProps, "result" | "badge" | "page"> {
  live: boolean;
  run: RunInfo;
  /** Its name, where the list holds runs of several. */
  vehicle: string | null | undefined;
  /** While it is drawn. */
  color: string | undefined;
  selected: boolean;
  /** There is something on screen to compare others with. */
  comparing: boolean;
  /** Null for that one itself, and for one without results. */
  onCompare: ((on: boolean) => void) | null;
}

function Row({ run, vehicle, color, selected, comparing, onCompare, result, badge, live, page = runKind(run).page ?? "runs" }: RowProps) {
  const active = isActive(run);
  return (
    <li className={styles.run} data-selected={selected || undefined} data-comparing={comparing || undefined}>
      {comparing && <Checkbox hideLabel label={`Compare with ${run.name}`} checked={color !== undefined} disabled={!onCompare} onChange={(on) => onCompare?.(on)} />}
      <a href={href(page, [run.id])} aria-current={selected ? "page" : undefined}>
        {comparing && <span className={styles.dot} style={{ background: color }} />}
        <span className="truncate" {...tip(run.name)}>{run.name}</span>
        <span className={cx("truncate", styles.result)}>
          {vehicle && <span className={styles.vehicle}>{vehicle}</span>}
          {active ? run.progress_text || "Waiting" : hasResult(run, live) ? result(run) : run.status === "failed" ? "Could not be computed" : "Stopped"}
        </span>
      </a>
      <span className={styles.state}>
        {run.status === "running" ? (
          <span className={styles.progress}>
            <Progress value={run.progress} label={`Progress of ${run.name}`} />
          </span>
        ) : active || run.status === "failed" ? (
          <RunStatusLabel run={run} />
        ) : (
          <>
            {badge?.(run)}
            <time dateTime={run.created}>{formatAgo(run.created)}</time>
          </>
        )}
      </span>
    </li>
  );
}
