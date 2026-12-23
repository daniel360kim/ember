import { useEffect, useRef, useState, type KeyboardEvent } from "react";

interface ListKeys {
  /** Number of rows. */
  count: number;
  /** Rows the highlight skips. */
  isDisabled?: (index: number) => boolean;
  onPick: (index: number) => void;
  initial?: number;
}

/**
 * Highlight and keyboard handling shared by Select, Menu and the command palette. Give the
 * scrolling element `listRef` and each row `data-index`; the highlighted row stays in view.
 */
export function useListKeys({ count, isDisabled = () => false, onPick, initial = 0 }: ListKeys) {
  const [active, setActive] = useState(initial);
  const listRef = useRef<HTMLDivElement>(null);
  const index = Math.min(active, count - 1);

  useEffect(() => {
    listRef.current?.querySelector(`[data-index="${index}"]`)?.scrollIntoView({ block: "nearest" });
  }, [index]);

  const step = (from: number, by: 1 | -1) => {
    for (let i = 0, next = from; i < count; i++) {
      next = (next + by + count) % count;
      if (!isDisabled(next)) return next;
    }
    return from;
  };

  /** Returns whether the key was used. */
  const onKeyDown = (event: KeyboardEvent): boolean => {
    if (count === 0) return false;
    switch (event.key) {
      case "ArrowDown":
        setActive(step(index, 1));
        break;
      case "ArrowUp":
        setActive(step(index, -1));
        break;
      case "PageDown":
        setActive(step(Math.min(index + 9, count - 2), 1));
        break;
      case "PageUp":
        setActive(step(Math.max(index - 9, 1), -1));
        break;
      case "Enter":
        if (index >= 0 && !isDisabled(index)) onPick(index);
        break;
      default:
        return false;
    }
    event.preventDefault();
    return true;
  };

  return { active: index, setActive, listRef, onKeyDown };
}
