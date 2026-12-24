import { useMemo, useRef } from "react";
import type { LogRow } from "../../../api/types";
import { LogView } from "../../../domain/LogView";
import type { Evaluation } from "../../../domain/training";
import { useSize } from "../../../lib/dom";
import { formatDuration, formatFixed, formatNumber } from "../../../lib/format";
import { DataTable, type Column } from "../../../ui";
import styles from "../train.module.css";
import { stepsParts } from "../words";

interface RecordProps {
  /** Whether everything is known that has happened until now. */
  loaded: boolean;
  /** In order of the training. */
  evaluations: readonly Evaluation[];
  best: number | null;
  /** Iteration whose flights are on screen. */
  shown: number | null;
  onShow: (iteration: number) => void;
  log: LogRow[];
  live: boolean;
  landing: boolean;
}

/** What happened: every evaluation with its numbers, the newest first, and what the job had to say. */
export function Record({ loaded, evaluations, best, shown, onShow, log, live, landing }: RecordProps) {
  const rows = useMemo(() => evaluations.toReversed(), [evaluations]);
  const box = useRef<HTMLDivElement>(null);
  const roomy = (useSize(box)?.width ?? 0) >= ROOMY;
  const columns = useMemo(() => columnsFor(best, landing).filter(({ id }) => roomy || id !== "time"), [best, landing, roomy]);
  return (
    <div ref={box} className={styles.record}>
      {log.length > 0 && (
        <div className={styles.messages}>
          <LogView rows={log} live={live} />
        </div>
      )}
      <DataTable
        label="Evaluations" columns={columns} rows={rows} rowKey={(e) => String(e.iteration)} selected={shown === null ? null : String(shown)} onSelect={(_, e) => onShow(e.iteration)} rowHeight={26}
        empty={!loaded ? "Loading the evaluations" : live ? "The first evaluation is under way." : "It ended before the first evaluation."}
      />
    </div>
  );
}

/** px in which all columns fit. */
const ROOMY = 410;

const columnsFor = (best: number | null, landing: boolean): Column<Evaluation>[] => [
  { id: "iteration", header: "Iteration", numeric: true, width: "88px", value: (e) => e.iteration, cell: (e) => <>{e.iteration === best && <span className={styles.bestMark}>best</span>} {e.iteration}</> },
  { id: "steps", header: "Steps", hint: "Control steps of all rockets until then", numeric: true, value: (e) => e.env_steps, cell: (e) => stepsParts(e.env_steps)[0] },
  { id: "time", header: "After", hint: "Time spent on the training until then", numeric: true, width: "94px", value: (e) => e.wall_time, cell: (e) => formatDuration(e.wall_time) },
  { id: "cost", header: "Cost", numeric: true, width: "62px", value: (e) => e.cost, cell: (e) => formatNumber(e.cost, 3) },
  { id: "held", header: landing ? "Landed" : "Held, %", numeric: true, width: "66px", value: (e) => e.success_rate, cell: (e) => formatFixed(100 * e.success_rate, 1) },
  { id: "tilt", header: "Tilt, °", hint: "19 of 20 flights stay below it", numeric: true, width: "58px", value: (e) => e.tilt_p95, cell: (e) => formatFixed(e.tilt_p95, 1) },
];
