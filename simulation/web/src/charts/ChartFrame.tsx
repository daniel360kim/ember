import { useMemo, useState, type CSSProperties, type ReactNode } from "react";
import { cx, download, slug } from "../lib/dom";
import { formatNumber } from "../lib/format";
import { DataTable, Dialog, DownloadIcon, IconButton, Menu, MoreIcon, ResetIcon, TableIcon, tip, toast, type Column, type MenuEntry } from "../ui";
import styles from "./charts.module.css";
import { toCsv, type Table } from "./export";

/** Height of a chart: pixels, or "fill" to take what the container has left. */
export type ChartHeight = number | "fill";

interface ChartFrameProps {
  title: string;
  unit?: string;
  height: ChartHeight;
  legend?: ReactNode;
  /** Shows the button that undoes a zoom. */
  onResetZoom?: (() => void) | null;
  /** Entries before the exports, such as a logarithmic axis. */
  options?: MenuEntry[];
  actions?: ReactNode;
  /** There is nothing to export yet. */
  empty?: boolean;
  table: () => Table;
  image: () => Promise<Blob>;
  children: ReactNode;
}

/** Title, legend and menu around any chart. Every chart can be read as a table and exported. */
export function ChartFrame({ title, unit, height, legend, onResetZoom, options = [], actions, empty = false, table, image, children }: ChartFrameProps) {
  const [showTable, setShowTable] = useState(false);
  const menu: MenuEntry[] = [
    ...options,
    ...(options.length ? (["separator"] as const) : []),
    { label: "Show as table", icon: TableIcon, disabled: empty, onSelect: () => setShowTable(true) },
    { label: "Download CSV", icon: DownloadIcon, disabled: empty, onSelect: () => download(toCsv(table()), `${slug(title)}.csv`) },
    {
      label: "Download image", icon: DownloadIcon, disabled: empty,
      onSelect: () => void image().then((blob) => download(blob, `${slug(title)}.png`), (e: unknown) => toast.error("The image could not be created", e)),
    },
  ];
  return (
    <figure className={cx(styles.figure, height === "fill" && styles.fill)} style={height === "fill" ? undefined : { height }}>
      <figcaption className={styles.header}>
        <span className={cx("section truncate", styles.title)}>
          {title}
          {unit && <small>{unit}</small>}
        </span>
        <div className={styles.legend}>{legend}</div>
        <div className={styles.actions}>
          {actions}
          {onResetZoom && <IconButton icon={ResetIcon} label="Reset zoom" size="sm" onClick={onResetZoom} />}
          <Menu align="end" items={menu} trigger={<IconButton icon={MoreIcon} label={`Options for ${title}`} size="sm" />} />
        </div>
      </figcaption>
      {children}
      {showTable && <TableDialog title={title} table={table()} onClose={() => setShowTable(false)} />}
    </figure>
  );
}

function TableDialog({ title, table, onClose }: { title: string; table: Table; onClose: () => void }) {
  const columns = useMemo(
    (): Column<number>[] =>
      table.headers.map((header, c) => ({ id: String(c), header, numeric: true, value: (i) => table.columns[c]![i], cell: (i) => formatNumber(table.columns[c]![i], 6) })),
    [table],
  );
  const rows = useMemo(() => Array.from({ length: table.columns[0]!.length }, (_, i) => i), [table]);
  return (
    <Dialog title={title} width={Math.min(1000, 160 + 130 * columns.length)} flush onClose={onClose}>
      <div className={styles.table}>
        <DataTable label={title} columns={columns} rows={rows} rowKey={String} />
      </div>
    </Dialog>
  );
}

interface LegendEntryProps {
  label: string;
  /** Leaves the name to the tooltip, where another legend on the page explains the colours. */
  compact?: boolean;
  color: string;
  shape?: "line" | "dot" | "bar";
  dashed?: boolean;
  /** Current value, already formatted. */
  reading?: string;
  shown?: boolean;
  onToggle?: () => void;
  /** Double click: show only this one, or everything again. */
  onIsolate?: () => void;
}

export function LegendEntry({ label, compact, color, shape = "line", dashed, reading, shown = true, onToggle, onIsolate }: LegendEntryProps) {
  const content = (
    <>
      <span className={styles.key} style={{ "--key": color } as CSSProperties} data-shape={shape} data-dashed={dashed || undefined} />
      {!compact && label}
      {reading !== undefined && <span className={cx("num", styles.reading)}>{reading}</span>}
    </>
  );
  return onToggle ? (
    <button type="button" className={styles.entry} aria-label={label} aria-pressed={shown} onClick={onToggle} onDoubleClick={onIsolate} {...(compact && tip(label))}>
      {content}
    </button>
  ) : (
    <span className={styles.entry}>{content}</span>
  );
}
