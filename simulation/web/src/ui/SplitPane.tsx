import { useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from "react";
import { cx } from "../lib/dom";
import styles from "./layout.module.css";

interface SplitPaneProps {
  /** Key under which the size is remembered in this browser, e.g. "design.tree". */
  id: string;
  /** Initial size of the fixed side, px. A double click on the divider returns to it. */
  size: number;
  min?: number;
  max?: number;
  /** Which child has the fixed size; the other takes the rest. */
  fixed?: "first" | "second";
  /** "row": side by side; "column": one above the other. */
  direction?: "row" | "column";
  /** Hides the fixed side for the time being. What is in it stays as it is. */
  collapsed?: boolean;
  children: [ReactNode, ReactNode];
}

const storageKey = (id: string) => `ember-studio.split.${id}`;

function remembered(id: string): number | null {
  const stored = Number(localStorage.getItem(storageKey(id)));
  return stored > 0 ? stored : null;
}

/** Two panes with a divider that can be dragged or moved with the arrow keys. */
export function SplitPane({ id, size: initial, min = 160, max = 900, fixed = "first", direction = "row", collapsed = false, children }: SplitPaneProps) {
  const [size, setSize] = useState(() => remembered(id) ?? initial);
  const [dragging, setDragging] = useState(false);
  const container = useRef<HTMLDivElement>(null);
  const drag = useRef({ pointer: 0, size: 0 });
  const row = direction === "row";

  const resize = (wanted: number) => {
    const { clientWidth, clientHeight } = container.current!;
    const available = (row ? clientWidth : clientHeight) - min; // the other side stays usable
    const next = Math.round(Math.max(min, Math.min(wanted, max, Math.max(min, available))));
    setSize(next);
    localStorage.setItem(storageKey(id), String(next));
  };
  const towardsLarger = fixed === "first" ? 1 : -1;
  const pointer = (event: PointerEvent) => (row ? event.clientX : event.clientY);

  const onPointerDown = (event: PointerEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = { pointer: pointer(event), size };
    setDragging(true);
  };
  const onPointerMove = (event: PointerEvent) => {
    if (dragging) resize(drag.current.size + (pointer(event) - drag.current.pointer) * towardsLarger);
  };
  const onKeyDown = (event: KeyboardEvent) => {
    const step = { ArrowRight: row ? 1 : 0, ArrowLeft: row ? -1 : 0, ArrowDown: row ? 0 : 1, ArrowUp: row ? 0 : -1 }[event.key];
    if (!step) return;
    event.preventDefault();
    resize(size + step * towardsLarger * (event.shiftKey ? 64 : 16));
  };

  const pane = (index: 0 | 1) => {
    const isFixed = (fixed === "first") === (index === 0);
    return (
      <div className={isFixed ? styles.fixed : styles.fluid} hidden={isFixed && collapsed} style={isFixed ? { [row ? "width" : "height"]: size, [row ? "maxWidth" : "maxHeight"]: "80%" } : undefined}>
        {children[index]}
      </div>
    );
  };

  return (
    <div ref={container} className={cx(styles.split, !row && styles.vertical)}>
      {pane(0)}
      <div
        role="separator"
        hidden={collapsed}
        tabIndex={0}
        aria-label="Resize"
        aria-orientation={row ? "vertical" : "horizontal"}
        aria-valuenow={size}
        aria-valuemin={min}
        aria-valuemax={max}
        className={styles.divider}
        data-dragging={dragging || undefined}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={() => setDragging(false)}
        onPointerCancel={() => setDragging(false)}
        onDoubleClick={() => resize(initial)}
        onKeyDown={onKeyDown}
      />
      {pane(1)}
    </div>
  );
}
