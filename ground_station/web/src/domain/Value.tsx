import type { CSSProperties, ReactNode } from "react";
import { cx } from "@studio/lib/dom";
import { tip, type Tone } from "@studio/ui";
import { digits, QUANTITIES, type QuantityName } from "./format";
import { toneColor } from "./phases";
import styles from "./value.module.css";

interface ValueProps {
  value: number | null | undefined;
  /** Decides unit, digits and the room that is kept free. */
  of: QuantityName;
  /** "xl" is read from two metres away. */
  size?: "sm" | "md" | "lg" | "xl";
  tone?: Tone;
  /** For values that do not come from the board now, such as those of a recorded flight. */
  still?: boolean;
  className?: string;
}

/** A number that does not move while it changes, dims when it is old and is gone when the board is. */
export function Value({ value, of, size = "md", tone, still = false, className }: ValueProps) {
  const { unit, width } = QUANTITIES[of];
  return (
    <span className={cx(styles.value, styles[size], className)}>
      <span className={cx("num", !still && "live", styles.digits)} style={{ minWidth: `${width}ch`, ...(tone && { color: toneColor(tone) }) } as CSSProperties}>
        {digits(value, of)}
      </span>
      {unit && <span className={styles.unit}>{unit}</span>}
    </span>
  );
}

interface ReadingProps extends ValueProps {
  label: string;
  /** What the number means. */
  hint?: string;
  /** A line below, such as "at 12.3 s". */
  note?: ReactNode;
}

/** A Value with its name above it. */
export function Reading({ label, hint, note, ...value }: ReadingProps) {
  return (
    <div className={styles.reading} {...tip(hint)}>
      <span className="section">{label}</span>
      <Value {...value} />
      {note !== undefined && <span className={cx("num", styles.note)}>{note}</span>}
    </div>
  );
}
