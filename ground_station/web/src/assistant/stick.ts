import { useCallback, useEffect, useLayoutEffect, useRef, useState, type RefObject } from "react";

/** px from the end that still count as the end. */
const NEAR = 24;

/**
 * Keeps the end of something that grows in view, unless somebody has scrolled up to read. `content` is whatever changes when
 * it grows. Returns whether the end is out of sight, and what goes back to it.
 */
export function useStickToEnd(ref: RefObject<HTMLElement | null>, content: unknown): { away: boolean; toEnd: () => void; look: () => void } {
  const [away, setAway] = useState(false);
  const stuck = useRef(true);
  const toEnd = useCallback(() => {
    stuck.current = true;
    setAway(false);
    if (ref.current) ref.current.scrollTop = ref.current.scrollHeight;
  }, [ref]);
  /** After scrolling, or after something in it was opened or closed. */
  const look = useCallback(() => {
    const { scrollHeight, scrollTop, clientHeight } = ref.current!;
    stuck.current = scrollHeight - scrollTop - clientHeight < NEAR;
    setAway(!stuck.current);
  }, [ref]);
  useLayoutEffect(() => {
    if (stuck.current) toEnd();
  }, [content, toEnd]);
  // The room for it changes too, when a question appears or the text field grows, and so does its length when a part unfolds.
  useEffect(() => {
    const element = ref.current!;
    const observer = new ResizeObserver(() => stuck.current && toEnd());
    observer.observe(element);
    // "toggle" does not bubble, so it is caught on the way down.
    element.addEventListener("toggle", look, true);
    return () => {
      observer.disconnect();
      element.removeEventListener("toggle", look, true);
    };
  }, [ref, toEnd, look]);
  return { away, toEnd, look };
}
