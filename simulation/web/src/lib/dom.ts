import { useEffect, useLayoutEffect, useRef, useState, type RefObject } from "react";

/** Joins class names, skipping the falsy ones. */
export const cx = (...names: (string | false | null | undefined)[]): string => names.filter(Boolean).join(" ");

export const isMac = typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.platform);

/** Always the latest version of a callback, for listeners that should not be re-attached. */
export function useLatest<T>(value: T): RefObject<T> {
  const ref = useRef(value);
  useLayoutEffect(() => {
    ref.current = value;
  });
  return ref;
}

/** A value once it has stopped changing for a moment. */
export function useSettled<T>(value: T, delay = 160): T {
  const [settled, setSettled] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setSettled(value), delay);
    return () => clearTimeout(timer);
  }, [value, delay]);
  return settled;
}

/** A value at most every `delay` ms while it keeps changing, and always the last one. */
export function usePaced<T>(value: T, delay: number): T {
  const [paced, setPaced] = useState(value);
  const latest = useLatest(value);
  const waiting = !Object.is(value, paced);
  useEffect(() => {
    if (!waiting) return;
    const timer = setTimeout(() => setPaced(latest.current), delay);
    return () => clearTimeout(timer);
  }, [waiting, paced, delay, latest]); // `paced`, because the next change may come before the last one has been drawn
  return paced;
}

/** Whether something has been so for `delay` ms without a break. */
export function useEnduring(condition: boolean, delay: number): boolean {
  const [enduring, setEnduring] = useState(false);
  useEffect(() => {
    if (!condition) return;
    const timer = setTimeout(() => setEnduring(true), delay);
    return () => {
      clearTimeout(timer);
      setEnduring(false);
    };
  }, [condition, delay]);
  return condition && enduring;
}

/** Size of an element in CSS pixels, null until it is laid out. */
export function useSize(ref: RefObject<HTMLElement | null>): { width: number; height: number } | null {
  const [size, setSize] = useState<{ width: number; height: number } | null>(null);
  useLayoutEffect(() => {
    const element = ref.current;
    if (!element) return;
    const measure = () => {
      const { clientWidth: width, clientHeight: height } = element;
      setSize((s) => (s && s.width === width && s.height === height ? s : { width, height }));
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, [ref]);
  return size;
}

/** Offers a file to the browser's download folder. */
export function download(content: Blob | string, name: string): void {
  const url = URL.createObjectURL(typeof content === "string" ? new Blob([content], { type: "text/plain" }) : content);
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

/** "Atlas v2 / flight" becomes "atlas-v2-flight", for file names. */
export const slug = (text: string): string => text.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "") || "ember";
