import type { ReactNode } from "react";
import { cx } from "../../../lib/dom";
import { formatFixed, formatNumber, sentence } from "../../../lib/format";
import { usePlaybackState, type Playback } from "../../../playback";
import { Notice } from "../../../ui";
import styles from "../fly.module.css";
import type { LogEntry } from "./log";

interface EventLogProps {
  log: readonly LogEntry[];
  playback: Playback;
  onGo: (time: number) => void;
  /** What the simulator had to say about the flight. */
  warnings: readonly string[];
  /** More about this flight, below. */
  children?: ReactNode;
}

/** What happened, in order. A click goes there. */
export function EventLog({ log, playback, onGo, warnings, children }: EventLogProps) {
  // The last thing that has happened by now.
  const current = usePlaybackState(playback, (s) => log.findLastIndex((entry) => entry.time <= s.time + 0.005));
  return (
    <div className={styles.log}>
      <ol aria-label="What happened">
        {log.map((entry, i) => (
          <li key={entry.id}>
            <button type="button" className={styles.entry} aria-current={i === current ? "step" : undefined} onClick={() => onGo(entry.time)}>
              <span className="num">{formatFixed(entry.time, entry.time < 100 ? 2 : 1)} s</span>
              <span className={styles.entryTitle}>{entry.title}</span>
              <span className="num dim">{entry.altitude === null ? "" : `${formatNumber(entry.altitude, 3)} m`}</span>
              <span className="num dim">{entry.speed > 0.05 ? `${formatNumber(entry.speed, 3)} m/s` : ""}</span>
              {entry.remark && (
                <span className={cx(styles.remark, entry.tone && styles[entry.tone])}>
                  {entry.remark}
                </span>
              )}
            </button>
          </li>
        ))}
      </ol>
      {warnings.map((warning) => (
        <Notice key={warning} tone="warn">
          {sentence(warning)}
        </Notice>
      ))}
      {children}
    </div>
  );
}
