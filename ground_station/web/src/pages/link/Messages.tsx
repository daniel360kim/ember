import { useEffect, useMemo, useRef, useState } from "react";
import { cx } from "@studio/lib/dom";
import {
  ArrowDownIcon, ArrowUpIcon, Button, CloseIcon, CopyIcon, DataTable, EmptyState, IconButton, Segmented, Select, type Column, type SelectOption,
} from "@studio/ui";
import type { FrameRow } from "@/api/types";
import { copy } from "./copy";
import { wallClock } from "./events";
import { useFollow } from "./follow";
import { FollowButton } from "./FollowButton";
import styles from "./link.module.css";
import { ABOUT, anatomy, isRefusal, messageMatcher, messagesAsText, type Direction, type Shown } from "./messages";
import { useTraffic } from "./traffic";

const DIRECTIONS = [
  { value: "both", label: "Both ways" },
  { value: "out", label: "To the board" },
  { value: "in", label: "From the board" },
] as const;

const CONTENTS = [
  { value: "words", label: "Words" },
  { value: "bytes", label: "Bytes" },
] as const;

const WHAT: SelectOption<Shown>[] = [
  { value: "commands", label: "Commands and answers" },
  { value: "all", label: "Everything" },
];

const columns = (bytes: boolean): Column<FrameRow>[] => [
  { id: "time", header: "Time", width: "120px", sortable: false, value: (f) => f.at, cell: (f) => <span className="num">{wallClock(f.at, true)}</span> },
  { id: "direction", header: "Direction", width: "128px", sortable: false, value: (f) => f.direction, cell: (f) => <Way direction={f.direction} /> },
  { id: "type", header: "Type", width: "142px", sortable: false, value: (f) => f.type, cell: (f) => <span className="num">{f.type}</span> },
  {
    id: "contents", header: bytes ? "Bytes" : "Contents", sortable: false, value: (f) => f.text,
    cell: (f) => (bytes ? <span className="num">{f.hex.toUpperCase()}</span> : <span className={cx(isRefusal(f) && styles.refused)}>{f.text}</span>),
  },
];
const IN_WORDS = columns(false);
const IN_BYTES = columns(true);

function Way({ direction }: { direction: FrameRow["direction"] }) {
  const Arrow = direction === "out" ? ArrowUpIcon : ArrowDownIcon;
  return (
    <span className={styles.way} data-direction={direction}>
      <Arrow size={13} />
      {direction === "out" ? "To the board" : "From the board"}
    </span>
  );
}

/** What goes over the cable. The station sends it only while this is on the screen. */
export function Messages() {
  const messages = useTraffic();
  const [what, setWhat] = useState<Shown>("commands");
  const [direction, setDirection] = useState<Direction>("both");
  const [contents, setContents] = useState<"words" | "bytes">("words");
  const [selected, setSelected] = useState<FrameRow | null>(null);
  const matches = useMemo(() => messageMatcher(what, direction), [what, direction]);
  const following = useFollow(messages, matches);
  const { rows, held } = following;
  const newestFirst = useMemo(() => rows.toReversed(), [rows]);
  const types = [...new Set(messages.map((f) => f.type))].sort().join(" ");
  const options = useMemo(() => [...WHAT, ...types.split(" ").filter(Boolean).map((value) => ({ value, label: value, group: "One type" }))], [types]);

  const table = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const scroller = table.current?.firstElementChild;
    if (held === null && scroller) scroller.scrollTop = 0;
  }, [held, what, direction]);

  const look = (frame: FrameRow) => {
    setSelected(frame);
    following.hold("look"); // or it would run away
  };
  const close = () => {
    setSelected(null);
    if (held === "look") following.follow();
  };
  return (
    <>
      <div className={styles.actions}>
        <FollowButton following={following} />
        <IconButton icon={CopyIcon} label="Copy the messages below" size="sm" disabled={rows.length === 0} onClick={() => void copy(messagesAsText(rows), rows.length, "message")} />
      </div>
      <div className={styles.filters}>
        <Select size="sm" className={styles.what} aria-label="Which messages" options={options} value={what} onChange={setWhat} searchable={false} />
        <Segmented label="Direction" size="sm" options={DIRECTIONS} value={direction} onChange={setDirection} />
        <Segmented label="Contents" size="sm" options={CONTENTS} value={contents} onChange={setContents} />
      </div>
      <div
        ref={table} className={styles.table}
        onScrollCapture={(event) => following.scrolled((event.target as HTMLElement).scrollTop)}
        onKeyDown={(event) => event.key === "Escape" && selected && close()}
      >
        <DataTable
          label="Messages" columns={contents === "bytes" ? IN_BYTES : IN_WORDS} rows={newestFirst} rowKey={(f) => String(f.n)} rowHeight={25}
          selected={selected && String(selected.n)} onSelect={(_, frame) => look(frame)}
          empty={
            <EmptyState title={what === "commands" ? "No commands or answers yet" : "No such message yet"} actions={what !== "all" && <Button onClick={() => (setWhat("all"), setDirection("both"))}>Show everything</Button>}>
              {messages.length > 0
                ? `Messages are listed from when this page is opened. ${messages.length.toLocaleString("en-US")} others have come: telemetry${what === "commands" ? " and pings, which are left out here" : " and answers"}.`
                : "Messages are listed from when this page is opened. Nothing arrives now."}
            </EmptyState>
          }
        />
      </div>
      {selected && <Detail frame={selected} onClose={close} />}
    </>
  );
}

/** One message in full. */
function Detail({ frame, onClose }: { frame: FrameRow; onClose: () => void }) {
  return (
    <section className={styles.message} aria-label="The selected message">
      <header>
        <strong className="num">{frame.type}</strong>
        <span className="dim">{ABOUT[frame.type] ?? "Not in the protocol that this program knows"}</span>
        <span className={cx("num", styles.when)}>{wallClock(frame.at, true)}</span>
        <IconButton icon={CopyIcon} label="Copy this message" size="sm" onClick={() => void copy(messagesAsText([frame]), 1, "message")} />
        <IconButton icon={CloseIcon} label="Close" size="sm" onClick={onClose} />
      </header>
      <p className={cx(isRefusal(frame) && styles.refused)}>{frame.text}</p>
      <dl className={styles.bytes}>
        {anatomy(frame.hex).map(({ name, hex }) => (
          <div key={name}>
            <dt>{name}</dt>
            <dd className="num">{hex.toUpperCase()}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}
