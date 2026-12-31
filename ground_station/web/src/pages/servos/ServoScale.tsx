import type { ReactNode } from "react";
import { cx } from "@studio/lib/dom";
import { WarningIcon } from "@studio/ui";
import type { Pair, Warning } from "./angles";
import styles from "./scale.module.css";

const MAX = 180;
const LABELS = [0, 45, 90, 135, 180];
const LINES = Array.from({ length: 19 }, (_, i) => 10 * i);
const at = (angle: number): string => `${(100 * Math.min(Math.max(angle, 0), MAX)) / MAX}%`;
const span = ([from, to]: Pair) => ({ left: at(Math.min(from, to)), width: `calc(${at(Math.max(from, to))} - ${at(Math.min(from, to))})` });

interface ServoScaleProps {
  /** Between which angles the servo may stand, by the board. */
  limits: Pair;
  /** Edited limits that are not saved yet. */
  edited: Pair | null;
  /** What it needs for its work. */
  working: Pair;
  /** Angles that have a name. */
  marks: readonly number[];
  now: number | null;
  /** What the marks on it say. */
  legend: { now: ReactNode; working: ReactNode };
  /** What the limits take away. */
  warning: Warning | null;
}

/** The whole way of a servo, 0 to 180 deg: where it may go, where it has to go, and where it stands. Only for looking at. */
export function ServoScale({ limits, edited, working, marks, now, legend, warning }: ServoScaleProps) {
  return (
    <div className={styles.scale}>
      <div className={styles.bar} aria-hidden>
        {LINES.map((angle) => (
          <span key={angle} className={styles.line} style={{ left: at(angle) }} />
        ))}
        <span className={styles.track} />
        <span className={styles.limits} style={span(limits)} />
        <span className={styles.working} style={span(working)} />
        {marks.map((angle, i) => (
          <span key={i} className={styles.mark} style={{ left: at(angle) }} />
        ))}
        {edited?.map((angle, i) => <span key={i} className={styles.edited} style={{ left: at(angle) }} />)}
        {now !== null && <span className={cx(styles.now, "live-picture")} style={{ left: at(now) }} />}
        {LABELS.map((angle) => (
          <span key={angle} className={cx("num", styles.label)} style={{ left: at(angle) }}>
            {angle}°
          </span>
        ))}
      </div>
      <div className={styles.below}>
        <ul className={styles.legend}>
          <li data-kind="now">{legend.now}</li>
          <li data-kind="working">{legend.working}</li>
          <li data-kind="limits">Limits</li>
        </ul>
        <p className={styles.warning} data-tone={warning?.tone} role="status">
          {warning?.tone === "warn" && <WarningIcon size={13} />}
          {warning?.text}
        </p>
      </div>
    </div>
  );
}
