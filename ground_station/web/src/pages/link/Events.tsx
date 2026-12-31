import { memo, useLayoutEffect, useMemo, useRef, useState } from "react";
import { cx, download, useSize } from "@studio/lib/dom";
import {
  Button, CopyIcon, DownloadIcon, EmptyState, ErrorIcon, IconButton, Menu, SearchField, Segmented, StatusDot, SuccessIcon, Toggle, WarningIcon,
} from "@studio/ui";
import type { EventRow, Tone } from "@/api/types";
import { useEvents } from "@/live";
import { copy } from "./copy";
import { eventMatcher, eventsAsCsv, eventsAsText, fileName, KINDS, NO_FILTER, sessionTime, wallClock, type EventKind } from "./events";
import { useFollow } from "./follow";
import { FollowButton } from "./FollowButton";
import styles from "./link.module.css";
import { useLinkSettings } from "./settings";

/** Rows are of different heights, so all of them are drawn, but no more than this before somebody asks for them. */
const PAGE = 300;

const ORDERS = [
  { value: "first", label: "Newest first" },
  { value: "last", label: "Newest last" },
] as const;

/** What has happened, with every reason in full. */
export function Events() {
  const events = useEvents();
  const [filter, setFilter] = useState(NO_FILTER);
  const matches = useMemo(() => eventMatcher(filter), [filter]);
  const following = useFollow(events, matches);
  const { rows, held } = following;
  const newestFirst = useLinkSettings((s) => s.newestFirst);
  const [most, setMost] = useState(PAGE);
  const shown = useMemo(() => (newestFirst ? rows.slice(-most).reverse() : rows.slice(-most)), [rows, most, newestFirst]);
  const hidden = rows.length - shown.length;

  const list = useRef<HTMLDivElement>(null);
  const size = useSize(list);
  useLayoutEffect(() => {
    if (held === null) list.current!.scrollTop = newestFirst ? 0 : list.current!.scrollHeight;
  }, [shown, held, newestFirst, size]);

  const toggleKind = (kind: EventKind) => {
    const kinds = new Set(filter.kinds);
    if (!kinds.delete(kind)) kinds.add(kind);
    setFilter({ ...filter, kinds });
  };
  const count = rows.length === events.length ? "All" : rows.length.toLocaleString("en-US");
  const earlier = hidden > 0 && (
    <Button size="sm" variant="quiet" className={styles.earlier} onClick={() => (following.hold("hand"), setMost(most + PAGE))}>
      Show {Math.min(hidden, PAGE)} earlier events
    </Button>
  );
  return (
    <>
      <div className={styles.actions}>
        <FollowButton following={following} />
        <Segmented label="Order" size="sm" options={ORDERS} value={newestFirst ? "first" : "last"} onChange={(order) => useLinkSettings.setState({ newestFirst: order === "first" })} />
        <IconButton icon={CopyIcon} label="Copy the events below" size="sm" disabled={rows.length === 0} onClick={() => void copy(eventsAsText(rows), rows.length, "event")} />
        <Menu
          align="end"
          trigger={<IconButton icon={DownloadIcon} label="Save the events below" size="sm" disabled={rows.length === 0} />}
          items={[
            { heading: `${count} of ${events.length.toLocaleString("en-US")} events` },
            { label: "Save as text", onSelect: () => download(eventsAsText(rows), fileName("txt")) },
            { label: "Save as CSV", onSelect: () => download(new Blob([eventsAsCsv(rows)], { type: "text/csv" }), fileName("csv")) },
          ]}
        />
      </div>
      <div className={styles.filters}>
        <div className={styles.kinds} role="group" aria-label="Kinds of events">
          {(Object.keys(KINDS) as EventKind[]).map((kind) => (
            <button key={kind} type="button" aria-pressed={filter.kinds.has(kind)} onClick={() => toggleKind(kind)}>
              {KINDS[kind].many}
            </button>
          ))}
        </div>
        <Toggle label="Only problems" checked={filter.problems} onChange={(problems) => setFilter({ ...filter, problems })} />
        <SearchField size="sm" className={styles.search} placeholder="Find in the events" aria-label="Find in the events" value={filter.text} onChange={(text) => setFilter({ ...filter, text })} />
      </div>
      <div
        ref={list}
        className={styles.list}
        tabIndex={0}
        role="log"
        aria-label="Events"
        onScroll={({ currentTarget: { scrollTop, scrollHeight, clientHeight } }) => following.scrolled(newestFirst ? scrollTop : scrollHeight - scrollTop - clientHeight)}
      >
        {!newestFirst && earlier}
        {shown.map((event) => (
          <Event key={event.n} event={event} />
        ))}
        {newestFirst && earlier}
        {rows.length === 0 && (
          <EmptyState title={events.length ? "No event matches" : "Nothing has happened yet"} actions={events.length > 0 && <Button onClick={() => setFilter(NO_FILTER)}>Show all events</Button>}>
            {events.length ? undefined : "Connections, phases, commands, tests and alerts appear here."}
          </EmptyState>
        )}
      </div>
    </>
  );
}

const MARKS: Partial<Record<Tone, typeof ErrorIcon>> = { danger: ErrorIcon, warn: WarningIcon, ok: SuccessIcon };

const Event = memo(function Event({ event: { at, t, kind, tone, text, detail } }: { event: EventRow }) {
  const Mark = MARKS[tone];
  return (
    <article className={styles.event} data-tone={tone}>
      <time className="num" dateTime={at}>
        {wallClock(at)}
      </time>
      <span className={styles.kind}>{KINDS[kind].word}</span>
      <span className={styles.mark}>{Mark ? <Mark size={14} /> : <StatusDot tone={tone} />}</span>
      <p>
        <strong>{text}</strong>
        {detail && <span className={styles.detail}>{detail}</span>}
      </p>
      <span className={cx("num", styles.session)}>{sessionTime(t)}</span>
    </article>
  );
});
