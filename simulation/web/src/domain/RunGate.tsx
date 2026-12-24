import { useState, type ReactNode } from "react";
import type { RunInfo, RunKind } from "../api/types";
import { href } from "../app/router";
import { sentence } from "../lib/format";
import { useRun, useRunsStore } from "../state/runs";
import { EmptyState, ErrorIcon } from "../ui";
import { RUN_KINDS } from "./run";

interface RunGateProps {
  id: string;
  /** What the page can show. */
  kind: RunKind;
  /** What such a run is called: "calibration". */
  noun: string;
  /** Leads away from a run that is gone. */
  back: ReactNode;
  /** What goes around a message in place of the run, for a page whose header depends on the run. */
  frame?: (message: ReactNode) => ReactNode;
  children: (run: RunInfo) => ReactNode;
}

/** A run by the id in the address, or why there is nothing to show. */
export function RunGate({ id, kind, noun, back, frame = (message) => message, children }: RunGateProps) {
  const { info, error } = useRun(id);
  // Details stay in the cache when a run is deleted; the list knows.
  const listed = useRunsStore((s) => s.runs.some((r) => r.id === id));
  const [seen, setSeen] = useState(listed ? id : null);
  if (listed && seen !== id) setSeen(id);
  const { icon } = RUN_KINDS[kind];
  if (seen === id && !listed) return frame(<EmptyState icon={icon} title={`This ${noun} was deleted`} actions={back} />);
  if (!info) {
    return frame(
      <EmptyState icon={error ? ErrorIcon : undefined} title={error ? `This ${noun} cannot be shown` : `Loading the ${noun}`} actions={error && back}>
        {error && sentence(error.message)}
      </EmptyState>,
    );
  }
  if (info.kind !== kind) {
    return frame(
      <EmptyState icon={icon} title={`${info.name} is not a ${noun}`}>
        <a href={href("runs", [id])}>Look at it among the runs</a>
      </EmptyState>,
    );
  }
  return children(info);
}
