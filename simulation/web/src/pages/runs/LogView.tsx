import { useEffect, useRef, useState } from "react";
import type { LogRow } from "../../api/types";
import { formatDateTime } from "../../lib/format";
import { Button, EmptyState } from "../../ui";
import styles from "./runs.module.css";

/** A page of log; older lines are a click away. */
const TAIL = 1000;

/** Messages of a job, the newest at the bottom, where the view stays while more arrive. */
export function LogView({ rows, live }: { rows: LogRow[]; live: boolean }) {
  const [shown, setShown] = useState(TAIL);
  const end = useRef<HTMLDivElement>(null);
  const hidden = Math.max(0, rows.length - shown);

  // Whoever scrolled up is reading something: do not pull the text away.
  const atEnd = useRef(true);
  useEffect(() => {
    const marker = end.current;
    if (!marker) return;
    const observer = new IntersectionObserver(([entry]) => (atEnd.current = entry!.isIntersecting));
    observer.observe(marker);
    return () => observer.disconnect();
  }, [rows.length === 0]);
  useEffect(() => {
    if (atEnd.current) end.current?.scrollIntoView({ block: "end" });
  }, [rows.length]);

  if (rows.length === 0) return <EmptyState title={live ? "Nothing logged yet" : "The log is empty"} />;
  return (
    <div className={styles.log}>
      {hidden > 0 && (
        <div className={styles.more}>
          <Button size="sm" variant="quiet" onClick={() => setShown(shown + 5 * TAIL)}>
            Show {Math.min(hidden, 5 * TAIL).toLocaleString("en-US")} earlier lines
          </Button>
        </div>
      )}
      {rows.slice(hidden).map((row, i) => (
        <div key={hidden + i} className={styles.logRow} data-level={row.level}>
          <time dateTime={row.time} title={formatDateTime(row.time)}>
            {new Date(row.time).toLocaleTimeString("en-GB")}
          </time>
          <span>{row.level}</span>
          <p>{row.text}</p>
        </div>
      ))}
      <div ref={end} style={{ height: 1 }} />
    </div>
  );
}
