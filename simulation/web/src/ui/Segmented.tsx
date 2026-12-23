import type { KeyboardEvent, ReactNode } from "react";
import { cx } from "../lib/dom";
import styles from "./choice.module.css";
import type { Icon } from "./icons";
import { tip } from "./Tooltip";

export interface SegmentedOption<T> {
  value: T;
  label: ReactNode;
  icon?: Icon;
  hint?: string;
  disabled?: boolean;
}

interface SegmentedProps<T> {
  options: readonly SegmentedOption<T>[];
  value: T;
  onChange: (value: T) => void;
  /** Accessible name of the group. */
  label: string;
  size?: "md" | "sm";
  className?: string;
}

/** One of a few options, all visible. For more than about four use Select. */
export function Segmented<T extends string | number>({ options, value, onChange, label, size = "md", className }: SegmentedProps<T>) {
  const current = options.findIndex((o) => o.value === value);
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
    if (!step) return;
    event.preventDefault();
    for (let i = 1; i <= options.length; i++) {
      const next = (current + step * i + options.length * i) % options.length;
      if (options[next]!.disabled) continue;
      onChange(options[next]!.value);
      (event.currentTarget.children[next] as HTMLElement).focus();
      return;
    }
  };
  return (
    <div role="radiogroup" aria-label={label} className={cx(styles.segmented, size === "sm" && styles.small, className)} onKeyDown={onKeyDown}>
      {options.map(({ value: v, label: text, icon: IconShape, hint, disabled }, i) => (
        <button
          key={v}
          type="button"
          role="radio"
          aria-checked={v === value}
          tabIndex={v === value || (current < 0 && i === 0) ? 0 : -1}
          disabled={disabled}
          className={styles.segment}
          onClick={() => onChange(v)}
          {...tip(hint)}
        >
          {IconShape && <IconShape size={14} />}
          {text}
        </button>
      ))}
    </div>
  );
}
