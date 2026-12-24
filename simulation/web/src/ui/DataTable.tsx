import { useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent, type MouseEvent, type ReactNode } from "react";
import { cx, useSize } from "../lib/dom";
import { ChevronDownIcon, ChevronUpIcon } from "./icons";
import styles from "./table.module.css";
import { Checkbox } from "./Toggle";
import { tip } from "./Tooltip";

export interface Column<Row> {
  id: string;
  header: ReactNode;
  /** Used for sorting, and shown unless `cell` draws something else. */
  value: (row: Row) => string | number | null | undefined;
  cell?: (row: Row) => ReactNode;
  /** Right-aligned mono figures. */
  numeric?: boolean;
  /** CSS width; columns without one share the rest. */
  width?: string;
  sortable?: boolean;
  hint?: string;
}

export interface Sort {
  column: string;
  descending: boolean;
}

interface DataTableProps<Row> {
  /** Accessible name. */
  label: string;
  columns: readonly Column<Row>[];
  rows: readonly Row[];
  rowKey: (row: Row) => string;
  /** The row being looked at. */
  selected?: string | null;
  onSelect?: (key: string, row: Row) => void;
  /** Adds a checkbox column for picking several rows. */
  checked?: ReadonlySet<string>;
  onCheckedChange?: (keys: Set<string>) => void;
  initialSort?: Sort;
  rowHeight?: number;
  /** Shown instead of the rows when there are none. */
  empty?: ReactNode;
}

/** Tables longer than this draw only the rows in view. */
const VIRTUAL_FROM = 150;
const OVERSCAN = 8;
/** px */
const HEADER = 28;

function compare(a: string | number | null | undefined, b: string | number | null | undefined): number {
  if (typeof a === "number" && typeof b === "number") return a - b;
  return String(a).localeCompare(String(b), "en", { numeric: true });
}

/** Stable sort by one column; rows without a value stay at the end in both directions. */
export function sortRows<Row>(rows: readonly Row[], column: Column<Row> | undefined, descending: boolean): readonly Row[] {
  if (!column) return rows;
  const missing = (row: Row) => {
    const v = column.value(row);
    return v === null || v === undefined || Number.isNaN(v);
  };
  return [...rows].sort((a, b) => {
    if (missing(a) || missing(b)) return Number(missing(a)) - Number(missing(b));
    return compare(column.value(a), column.value(b)) * (descending ? -1 : 1);
  });
}

/** A table that fills its container and scrolls inside it. */
export function DataTable<Row>({
  label, columns, rows, rowKey, selected = null, onSelect, checked, onCheckedChange, initialSort, rowHeight = 28, empty,
}: DataTableProps<Row>) {
  const [sort, setSort] = useState<Sort | null>(initialSort ?? null);
  const [top, setTop] = useState(0);
  const scroll = useRef<HTMLDivElement>(null);
  const size = useSize(scroll);

  const sorted = useMemo(() => sortRows(rows, columns.find((c) => c.id === sort?.column), sort?.descending ?? false), [rows, columns, sort]);
  const cursor = sorted.findIndex((row) => rowKey(row) === selected);

  const virtual = sorted.length > VIRTUAL_FROM;
  const first = virtual ? Math.max(0, Math.floor(top / rowHeight) - OVERSCAN) : 0;
  const last = virtual ? Math.min(sorted.length, Math.ceil((top + (size?.height ?? 600)) / rowHeight) + OVERSCAN) : sorted.length;
  const width = columns.length + (checked ? 1 : 0);

  const changeSort = (column: string) =>
    setSort((s) => (s?.column !== column ? { column, descending: false } : s.descending ? null : { column, descending: true }));

  /** Where the table was scrolled to for the selected row. */
  const revealedAt = useRef(0);
  const reveal = () => {
    const element = scroll.current;
    if (!element || cursor < 0) return;
    const y = cursor * rowHeight;
    if (y < element.scrollTop) element.scrollTop = y;
    else if (y + rowHeight + HEADER > element.scrollTop + element.clientHeight) element.scrollTop = y + rowHeight + HEADER - element.clientHeight;
    revealedAt.current = element.scrollTop;
  };
  // Whoever selects a row, with the keyboard or somewhere else on the page, wants to see it.
  useLayoutEffect(reveal, [selected]);
  // So it stays in view while the page around the table changes, unless somebody has scrolled on.
  useLayoutEffect(() => {
    if (scroll.current?.scrollTop === revealedAt.current) reveal();
  }, [size?.height]);
  const go = (index: number) => {
    const row = sorted[index];
    if (row) onSelect?.(rowKey(row), row);
  };
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.target !== scroll.current) return;
    const target = { ArrowDown: cursor + 1, ArrowUp: Math.max(0, cursor - 1), Home: 0, End: sorted.length - 1 }[event.key];
    if (target === undefined) return;
    event.preventDefault();
    go(Math.min(target, sorted.length - 1));
  };

  const toggle = (key: string, on: boolean) => {
    const next = new Set(checked);
    if (on) next.add(key);
    else next.delete(key);
    onCheckedChange?.(next);
  };
  const allChecked = checked !== undefined && sorted.length > 0 && sorted.every((row) => checked.has(rowKey(row)));

  if (sorted.length === 0 && empty) return <>{empty}</>;
  return (
    <div
      ref={scroll}
      className={styles.scroll}
      tabIndex={onSelect ? 0 : undefined}
      onScroll={virtual ? (event) => setTop(event.currentTarget.scrollTop) : undefined}
      onKeyDown={onSelect && onKeyDown}
    >
      <table className={styles.table} aria-label={label} aria-rowcount={sorted.length} style={{ "--row": `${rowHeight}px` } as CSSProperties}>
        <thead>
          <tr>
            {checked && (
              <th className={styles.tight}>
                <Checkbox
                  hideLabel
                  label="Select all"
                  checked={allChecked}
                  indeterminate={!allChecked && checked.size > 0}
                  onChange={(on) => onCheckedChange?.(new Set(on ? sorted.map(rowKey) : []))}
                />
              </th>
            )}
            {columns.map((column) => {
              const direction = sort?.column === column.id ? (sort.descending ? "descending" : "ascending") : undefined;
              const Arrow = direction === "descending" ? ChevronDownIcon : ChevronUpIcon;
              return (
                <th key={column.id} style={{ width: column.width }} className={cx(column.numeric && styles.right)} aria-sort={direction} {...tip(column.hint)}>
                  {column.sortable === false ? (
                    column.header
                  ) : (
                    <button type="button" className={styles.sort} data-sorted={direction} onClick={() => changeSort(column.id)}>
                      {column.numeric && <Arrow size={11} />}
                      {column.header}
                      {!column.numeric && <Arrow size={11} />}
                    </button>
                  )}
                </th>
              );
            })}
          </tr>
        </thead>
        <tbody>
          {first > 0 && <Spacer height={first * rowHeight} span={width} />}
          {sorted.slice(first, last).map((row) => {
            const key = rowKey(row);
            return (
              <tr
                key={key}
                aria-selected={onSelect ? key === selected : undefined}
                data-cursor={key === selected || undefined}
                className={cx(onSelect && styles.clickable)}
                onClick={onSelect && (() => onSelect(key, row))}
              >
                {checked && (
                  <td className={styles.tight} onClick={(event: MouseEvent) => event.stopPropagation()}>
                    <Checkbox hideLabel label="Select row" checked={checked.has(key)} onChange={(on) => toggle(key, on)} />
                  </td>
                )}
                {columns.map((column) => (
                  <td key={column.id} className={cx(column.numeric && styles.right, column.numeric && styles.numeric)}>
                    {column.cell ? column.cell(row) : (column.value(row) ?? "—")}
                  </td>
                ))}
              </tr>
            );
          })}
          {last < sorted.length && <Spacer height={(sorted.length - last) * rowHeight} span={width} />}
        </tbody>
      </table>
    </div>
  );
}

function Spacer({ height, span }: { height: number; span: number }) {
  return (
    <tr className={styles.spacer} aria-hidden>
      <td colSpan={span} style={{ height }} />
    </tr>
  );
}
