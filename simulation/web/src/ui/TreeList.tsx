import { useEffect, useImperativeHandle, useMemo, useRef, useState, type CSSProperties, type DragEvent, type KeyboardEvent, type ReactNode, type Ref } from "react";
import { cx } from "../lib/dom";
import { ChevronRightIcon, type Icon } from "./icons";
import styles from "./table.module.css";

export interface TreeNode {
  id: string;
  label: ReactNode;
  icon?: Icon;
  /** Quiet text at the right edge. */
  meta?: ReactNode;
  children?: TreeNode[];
  /** May be dragged among its siblings. */
  movable?: boolean;
  /** May be dragged onto other nodes, those that `accepts` names. */
  detachable?: boolean;
}

interface TreeListProps {
  label: string;
  nodes: TreeNode[];
  selected: string | null;
  onSelect: (id: string) => void;
  /** Buttons that appear on the hovered or selected row. */
  actions?: (node: TreeNode) => ReactNode;
  /**
   * Called when a movable node is dropped, or moved with Alt+Up and Alt+Down. `index` is
   * its new position among its siblings.
   */
  onMove?: (id: string, index: number) => void;
  /** Whether a detachable node may be dropped onto another, to belong to it from then on. */
  accepts?: (id: string, onto: string) => boolean;
  onMoveInto?: (id: string, onto: string) => void;
  /** To give it the focus. */
  ref?: Ref<HTMLElement>;
}

interface FlatNode {
  node: TreeNode;
  depth: number;
  parent: string | null;
  index: number;
  siblings: number;
}

function flatten(nodes: TreeNode[], closed: ReadonlySet<string>, depth = 0, parent: string | null = null): FlatNode[] {
  return nodes.flatMap((node, index) => [
    { node, depth, parent, index, siblings: nodes.length },
    ...(node.children && !closed.has(node.id) ? flatten(node.children, closed, depth + 1, node.id) : []),
  ]);
}

/** Ids of the nodes that a node lies under, outermost first; null when it is not in the tree. */
function ancestorsOf(nodes: readonly TreeNode[], id: string): string[] | null {
  for (const node of nodes) {
    if (node.id === id) return [];
    const inside = node.children && ancestorsOf(node.children, id);
    if (inside) return [node.id, ...inside];
  }
  return null;
}

/** A hierarchy with single selection, keyboard navigation and dragging, among siblings or to another parent. */
export function TreeList({ label, nodes, selected, onSelect, actions, onMove, accepts, onMoveInto, ref }: TreeListProps) {
  const [closed, setClosed] = useState<ReadonlySet<string>>(new Set());
  const [drag, setDrag] = useState<{ from: FlatNode; over: string | null; side: "before" | "after" | "into" } | null>(null);
  const root = useRef<HTMLDivElement>(null);
  useImperativeHandle(ref, () => root.current!);
  const rows = useMemo(() => flatten(nodes, closed), [nodes, closed]);
  const current = rows.findIndex((r) => r.node.id === selected);

  // A node that was selected elsewhere may be out of sight, or in a branch that is closed.
  const above = selected === null ? null : ancestorsOf(nodes, selected);
  const known = above !== null;
  useEffect(() => {
    if (above?.some((id) => closed.has(id))) setClosed(new Set([...closed].filter((id) => !above.includes(id))));
  }, [selected, known]);
  const visible = current >= 0;
  useEffect(() => {
    if (visible) root.current!.querySelector("[data-cursor]")?.scrollIntoView({ block: "nearest" });
  }, [selected, visible]);

  const toggle = (id: string) =>
    setClosed((s) => {
      const next = new Set(s);
      if (!next.delete(id)) next.add(id);
      return next;
    });
  const go = (index: number) => {
    if (index < 0 && current >= 0) return; // a node at the top has nowhere to go
    const row = rows[Math.max(0, Math.min(index, rows.length - 1))];
    if (row) onSelect(row.node.id);
  };

  const onKeyDown = (event: KeyboardEvent) => {
    if (event.target !== root.current) return;
    const row = rows[current];
    const isOpen = row?.node.children !== undefined && !closed.has(row.node.id);
    const keys: Record<string, (() => void) | undefined> = {
      ArrowDown: () => go(current + 1),
      ArrowUp: () => go(current - 1),
      Home: () => go(0),
      End: () => go(rows.length - 1),
      // As in every tree: right opens and then enters, left closes and then leaves.
      ArrowRight: row?.node.children && (() => (isOpen ? go(current + 1) : toggle(row.node.id))),
      ArrowLeft: row && (() => (isOpen ? toggle(row.node.id) : go(rows.findIndex((r) => r.node.id === row.parent)))),
    };
    if (event.altKey) {
      const by = { ArrowUp: -1, ArrowDown: 1 }[event.key];
      if (!by || !row?.node.movable || !onMove) return;
      const index = row.index + by;
      if (index >= 0 && index < row.siblings) onMove(row.node.id, index);
    } else {
      const act = keys[event.key];
      if (!act) return;
      act();
    }
    event.preventDefault();
  };

  const onDragOver = (event: DragEvent<HTMLDivElement>, row: FlatNode) => {
    if (!drag) return;
    const into = drag.from.node.detachable && accepts?.(drag.from.node.id, row.node.id);
    const among = drag.from.node.movable && row.node.movable && row.parent === drag.from.parent;
    if (!into && !among) {
      if (drag.over) setDrag({ ...drag, over: null });
      return;
    }
    event.preventDefault();
    const box = event.currentTarget.getBoundingClientRect();
    const side = into ? "into" : event.clientY < box.top + box.height / 2 ? "before" : "after";
    if (drag.over !== row.node.id || drag.side !== side) setDrag({ ...drag, over: row.node.id, side });
  };
  const onDrop = (row: FlatNode) => {
    if (!drag || drag.over !== row.node.id) return;
    if (drag.side === "into") {
      setDrag(null);
      onMoveInto?.(drag.from.node.id, row.node.id);
      return;
    }
    const from = drag.from.index;
    const slot = row.index + (drag.side === "after" ? 1 : 0);
    const index = slot > from ? slot - 1 : slot; // taking it out moves the later ones up
    setDrag(null);
    if (index !== from) onMove?.(drag.from.node.id, index);
  };

  return (
    <div ref={root} role="tree" aria-label={label} tabIndex={0} className={styles.tree} onKeyDown={onKeyDown}>
      {rows.map((row) => {
        const { node, depth } = row;
        const open = node.children && !closed.has(node.id);
        const movable = Boolean((node.movable && onMove) || (node.detachable && onMoveInto));
        const IconShape = node.icon;
        return (
          <div
            key={node.id}
            role="treeitem"
            aria-level={depth + 1}
            aria-selected={node.id === selected}
            aria-expanded={node.children ? open : undefined}
            data-node={node.id}
            data-cursor={node.id === selected || undefined}
            data-drop={drag?.over === node.id && node.id !== drag.from.node.id ? drag.side : undefined}
            className={styles.node}
            style={{ "--depth": depth } as CSSProperties}
            draggable={movable}
            onClick={() => onSelect(node.id)}
            onDoubleClick={() => node.children && toggle(node.id)}
            onDragStart={(event) => {
              event.dataTransfer.effectAllowed = "move";
              setDrag({ from: row, over: null, side: "before" });
            }}
            onDragOver={(event) => onDragOver(event, row)}
            onDrop={() => onDrop(row)}
            onDragEnd={() => setDrag(null)}
          >
            {node.children ? (
              <button
                type="button"
                tabIndex={-1}
                aria-label={open ? "Collapse" : "Expand"}
                className={styles.expander}
                data-open={open || undefined}
                onClick={(event) => {
                  event.stopPropagation();
                  toggle(node.id);
                }}
              >
                <ChevronRightIcon size={12} />
              </button>
            ) : (
              <span className={styles.expander} />
            )}
            {IconShape && <IconShape size={14} className={styles.nodeIcon} />}
            <span className={cx("truncate", styles.nodeLabel)}>{node.label}</span>
            {node.meta !== undefined && <span className={cx("num", styles.nodeMeta)}>{node.meta}</span>}
            {actions && (
              <span className={styles.nodeActions} onClick={(event) => event.stopPropagation()}>
                {actions(node)}
              </span>
            )}
          </div>
        );
      })}
    </div>
  );
}
