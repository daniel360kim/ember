import { cloneElement, useEffect, useLayoutEffect, useReducer, useRef, useState, type ReactElement } from "react";
import { createPortal } from "react-dom";
import { place, type Side } from "./floating";
import { KeyHint } from "./KeyHint";
import styles from "./tooltip.module.css";

/**
 * Tooltips are plain data attributes on the element they explain. One TooltipHost, mounted
 * by the shell, watches the page and draws them, so a form with hundreds of labels costs
 * nothing until the pointer rests on one.
 */
interface TipOptions {
  keys?: string;
  side?: Side;
}

export interface TipProps {
  "data-tip"?: string;
  "data-tip-keys"?: string;
  "data-tip-side"?: Side;
}

/** Spread onto any element: `<span {...tip("Static margin in calibres")}>`. */
export function tip(text: string | undefined, { keys, side }: TipOptions = {}): TipProps {
  return text ? { "data-tip": text, "data-tip-keys": keys, "data-tip-side": side } : {};
}

interface TooltipProps extends TipOptions {
  text: string | undefined;
  children: ReactElement<TipProps>;
}

/** The same as a wrapper, for elements built elsewhere. Adds no markup. */
export function Tooltip({ text, children, ...options }: TooltipProps) {
  return cloneElement(children, tip(text, options));
}

const DELAY = 450;
/** Moving on to a neighbour shows its tooltip at once. */
const WARM = 400;

export function TooltipHost() {
  const [anchor, setAnchor] = useState<HTMLElement | null>(null);

  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    let current: HTMLElement | null = null;
    let hiddenAt = 0;

    const show = (element: HTMLElement, delay: number) => {
      if (element === current) return;
      hide();
      current = element;
      timer = setTimeout(() => element.isConnected && setAnchor(element), Date.now() - hiddenAt < WARM ? 0 : delay);
    };
    const hide = () => {
      clearTimeout(timer);
      if (current) hiddenAt = Date.now();
      current = null;
      setAnchor(null);
    };
    const find = (event: Event) => (event.target as Element | null)?.closest?.<HTMLElement>("[data-tip]") ?? null;

    const onOver = (event: PointerEvent) => {
      const element = event.pointerType === "touch" ? null : find(event);
      if (element) show(element, DELAY);
      else if (current) hide();
    };
    const onFocus = (event: FocusEvent) => {
      const element = find(event);
      if (element?.matches(":focus-visible")) show(element, DELAY);
    };
    const onKey = (event: KeyboardEvent) => event.key === "Escape" && hide();

    document.addEventListener("pointerover", onOver);
    document.addEventListener("focusin", onFocus);
    document.addEventListener("focusout", hide);
    document.addEventListener("pointerdown", hide, true);
    document.addEventListener("keydown", onKey);
    document.addEventListener("scroll", hide, true);
    return () => {
      hide();
      document.removeEventListener("pointerover", onOver);
      document.removeEventListener("focusin", onFocus);
      document.removeEventListener("focusout", hide);
      document.removeEventListener("pointerdown", hide, true);
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("scroll", hide, true);
    };
  }, []);

  return anchor && <Bubble key={anchor.dataset.tip} anchor={anchor} />;
}

function Bubble({ anchor }: { anchor: HTMLElement }) {
  const ref = useRef<HTMLDivElement>(null);
  const [position, setPosition] = useState<{ left: number; top: number } | null>(null);
  const [, refresh] = useReducer((changes: number) => changes + 1, 0);
  const { tip: text, tipKeys: keys, tipSide: side } = anchor.dataset;

  // What there is to say may change, or be over, while the pointer rests.
  useEffect(() => {
    const observer = new MutationObserver(refresh);
    observer.observe(anchor, { attributeFilter: ["data-tip", "data-tip-keys"] });
    return () => observer.disconnect();
  }, [anchor]);
  useLayoutEffect(() => {
    if (!ref.current) return;
    const { width, height } = ref.current.getBoundingClientRect();
    const view = { width: innerWidth, height: innerHeight };
    setPosition(place(anchor.getBoundingClientRect(), { width, height }, view, { side: (side as Side) ?? "bottom", align: "center", gap: 6 }));
    // A button that is only an icon already has this text as its name.
    if (anchor.getAttribute("aria-label") === text || anchor.hasAttribute("aria-describedby")) return;
    anchor.setAttribute("aria-describedby", "tooltip");
    return () => anchor.removeAttribute("aria-describedby");
  }, [anchor, side, text]);

  if (!text) return null;
  return createPortal(
    <div ref={ref} id="tooltip" role="tooltip" className={styles.tooltip} style={position ?? { visibility: "hidden", left: 0, top: 0 }}>
      {text}
      {keys && <KeyHint keys={keys} />}
    </div>,
    // Everything outside an open modal dialog is covered by it.
    anchor.closest("dialog") ?? document.body,
  );
}
