import { createContext, useContext, useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { cx, useLatest } from "../lib/dom";
import { place, type Align, type Side } from "./floating";
import styles from "./popover.module.css";

/**
 * Where floating layers are attached. A modal dialog makes everything outside it inert, so
 * lists opened from inside a dialog have to live in it.
 */
export const LayerContext = createContext<HTMLElement | null>(null);

interface PopoverProps {
  /** Element the popover belongs to. Clicks on it do not count as clicks outside. */
  anchor: HTMLElement | null;
  onClose: () => void;
  side?: Side;
  align?: Align;
  /** At least as wide as the anchor, for lists that drop from a field. */
  matchWidth?: boolean;
  className?: string;
  style?: CSSProperties;
  children: ReactNode;
}

/**
 * A floating panel. Render it only while it is open; it closes on Escape and on a click
 * elsewhere. The element marked `data-autofocus` receives the focus.
 */
export function Popover({ anchor, onClose, side = "bottom", align = "start", matchWidth = false, className, style, children }: PopoverProps) {
  const ref = useRef<HTMLDivElement>(null);
  const layer = useContext(LayerContext);
  const close = useLatest(onClose);
  const [position, setPosition] = useState<CSSProperties>({ visibility: "hidden", left: 0, top: 0 });

  useLayoutEffect(() => {
    const element = ref.current;
    if (!element || !anchor) return;
    const update = () => {
      const box = anchor.getBoundingClientRect();
      const size = { width: Math.max(element.offsetWidth, matchWidth ? box.width : 0), height: element.offsetHeight };
      setPosition({ ...place(box, size, { width: innerWidth, height: innerHeight }, { side, align }), minWidth: matchWidth ? box.width : undefined });
    };
    update();
    const observer = new ResizeObserver(update);
    observer.observe(element);
    addEventListener("resize", update);
    addEventListener("scroll", update, true);
    return () => {
      observer.disconnect();
      removeEventListener("resize", update);
      removeEventListener("scroll", update, true);
    };
  }, [anchor, side, align, matchWidth]);

  // Not autoFocus: that acts before the panel has been placed, and what is hidden cannot take the focus.
  const placed = position.visibility !== "hidden";
  useLayoutEffect(() => {
    if (placed) ref.current?.querySelector<HTMLElement>("[data-autofocus]")?.focus({ preventScroll: true });
  }, [placed]);

  // React events bubble through portals, so this also sees clicks in popovers opened from this one.
  const inside = useRef(false);
  useEffect(() => {
    const onPointerDown = (event: PointerEvent) => {
      if (!inside.current && !anchor?.contains(event.target as Node)) close.current();
      inside.current = false;
    };
    // The focus may still be on the button that opened it.
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented) return;
      event.preventDefault(); // keeps an enclosing dialog open
      close.current();
    };
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [anchor, close]);

  return createPortal(
    <div
      ref={ref}
      className={cx(styles.popover, className)}
      style={{ ...style, ...position }}
      onPointerDownCapture={() => (inside.current = true)}
      onKeyDown={(event) => {
        if (event.key !== "Escape") return;
        event.preventDefault();
        event.stopPropagation(); // a popover around this one stays open
        close.current();
        anchor?.focus();
      }}
    >
      {children}
    </div>,
    layer ?? document.body,
  );
}
