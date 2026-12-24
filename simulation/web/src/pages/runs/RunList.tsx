import { useMemo, useRef, useState } from "react";
import type { RunInfo, RunKind } from "../../api/types";
import { ofSeveralVehicles, RUN_KINDS, runDuration, runKind, RunStatusLabel } from "../../domain/run";
import { useSize } from "../../lib/dom";
import { formatAgo, formatDuration } from "../../lib/format";
import { score } from "../../lib/search";
import { isActive } from "../../state/runs";
import { DataTable, EmptyState, Progress, SearchField, Select, type Column } from "../../ui";
import styles from "./runs.module.css";

type StatusFilter = "all" | "active" | "done" | "failed";

const STATUS_FILTERS = [
  { value: "all", label: "Any status" },
  { value: "active", label: "Running" },
  { value: "done", label: "Finished" },
  { value: "failed", label: "Failed" },
] as const;

const matches: Record<StatusFilter, (run: RunInfo) => boolean> = {
  all: () => true,
  active: isActive,
  done: (run) => run.status === "done" || run.status === "stopped",
  failed: (run) => run.status === "failed",
};

/** Width of a column with vehicles, px. */
const VEHICLE = 108;

/** `colors`: how the run is drawn in the charts next to the list. */
const columns = (colors: ReadonlyMap<string, string>): Column<RunInfo>[] => [
  {
    id: "name", header: "Name", value: (run) => run.name,
    cell: (run) => {
      const { icon: IconShape, label } = runKind(run);
      return (
        <span className={styles.name}>
          <IconShape size={14} aria-label={label} aria-hidden={false} role="img" style={{ color: colors.get(run.id) }} />
          <span className="truncate">{run.name}</span>
        </span>
      );
    },
  },
  { id: "vehicle", header: "Vehicle", width: `${VEHICLE}px`, value: (run) => run.vehicle, cell: (run) => <span className="truncate dim">{run.vehicle}</span> },
  {
    id: "status", header: "Status", width: "104px", value: (run) => run.status,
    cell: (run) =>
      run.status === "running" ? (
        <span className={styles.running}>
          <Progress value={run.progress} label="Progress" />
          <span className="num">{Math.round(run.progress * 100)}%</span>
        </span>
      ) : (
        <RunStatusLabel run={run} />
      ),
  },
  { id: "duration", header: "Took", width: "92px", numeric: true, value: (run) => runDuration(run), cell: (run) => formatDuration(runDuration(run)) },
  { id: "created", header: "Started", width: "104px", value: (run) => run.created, cell: (run) => <span className="dim">{formatAgo(run.created)}</span> },
];

/** In a list narrower than this, px, the name gets the room of the vehicle and the duration. */
const NARROW = 440;

interface RunListProps {
  runs: RunInfo[];
  selected: string | null;
  onSelect: (id: string) => void;
  checked: ReadonlySet<string>;
  onCheckedChange: (ids: Set<string>) => void;
  colors: ReadonlyMap<string, string>;
}

export function RunList({ runs, selected, onSelect, checked, onCheckedChange, colors }: RunListProps) {
  const [text, setText] = useState("");
  const [kind, setKind] = useState<RunKind | "all">("all");
  const [status, setStatus] = useState<StatusFilter>("all");
  const shown = useMemo(
    () => runs.filter((run) => (kind === "all" || run.kind === kind) && matches[status](run) && score(`${run.name} ${run.vehicle ?? ""} ${runKind(run).label} ${run.id}`, text) > 0),
    [runs, kind, status, text],
  );
  const list = useRef<HTMLDivElement>(null);
  const size = useSize(list);
  const several = ofSeveralVehicles(runs);
  const width = size?.width ?? Infinity;
  const [showVehicle, showDuration] = [several && width >= NARROW, width >= NARROW + (several ? VEHICLE : 0)];
  const cells = useMemo(() => columns(colors).filter((c) => (c.id !== "vehicle" || showVehicle) && (c.id !== "duration" || showDuration)), [colors, showVehicle, showDuration]);
  const kinds = [{ value: "all" as const, label: "All kinds" }, ...(Object.keys(RUN_KINDS) as RunKind[]).filter((k) => runs.some((r) => r.kind === k)).map((k) => ({ value: k, label: RUN_KINDS[k].label }))];
  return (
    <div ref={list} className={styles.list}>
      <div className={styles.filters}>
        <SearchField size="sm" value={text} onChange={setText} placeholder={several ? "Filter by name or vehicle" : "Filter by name"} aria-label="Filter runs" />
        <Select size="sm" aria-label="Kind" options={kinds} value={kind} onChange={setKind} />
        <Select size="sm" aria-label="Status" options={STATUS_FILTERS} value={status} onChange={setStatus} />
      </div>
      <div className={styles.rows}>
        <DataTable
          label="Runs"
          columns={cells}
          rows={shown}
          rowKey={(run) => run.id}
          selected={selected}
          onSelect={onSelect}
          checked={checked}
          onCheckedChange={onCheckedChange}
          rowHeight={30}
          empty={<EmptyState title="No run matches">Change the filters to see more of them.</EmptyState>}
        />
      </div>
    </div>
  );
}
