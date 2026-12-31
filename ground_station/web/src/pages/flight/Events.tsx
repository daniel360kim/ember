import type { CSSProperties } from "react";
import { ErrorIcon, Panel, SuccessIcon, tip, WarningIcon } from "@studio/ui";
import { href } from "@/app/router";
import { toneColor } from "@/domain/phases";
import { useEvents } from "@/live";
import styles from "./flight.module.css";

const MOST = 40;
const MARKS = { ok: SuccessIcon, warn: WarningIcon, danger: ErrorIcon } as const;

/** What has happened, the newest first, each with its reason. */
export function Events() {
  const events = useEvents();
  return (
    <Panel title="Events" flush className={styles.events} actions={<a href={href("link")}>All events</a>}>
      <ol className={styles.eventList} role="log">
        {events.slice(-MOST).reverse().map(({ n, at, tone, text, detail }) => {
          const Mark = tone in MARKS ? MARKS[tone as keyof typeof MARKS] : null;
          return (
            <li key={n} style={{ "--tone": toneColor(tone) } as CSSProperties} data-tone={tone}>
              {Mark ? <Mark size={13} /> : <i />}
              <span>{text}</span>
              <time className="num" dateTime={at}>
                {at.slice(11, 19)}
              </time>
              {detail && <p {...tip(detail)}>{detail}</p>}
            </li>
          );
        })}
      </ol>
    </Panel>
  );
}
