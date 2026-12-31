import { memo, useEffect, useRef } from "react";
import { cx } from "@studio/lib/dom";
import { ArrowDownIcon, Button, CheckIcon, ChevronRightIcon, ErrorIcon, Notice, StatusDot } from "@studio/ui";
import type { AssistantItem } from "../api/types";
import { useAssistantView } from "../live";
import styles from "./drawer.module.css";
import { Inline, Markdown } from "./Markdown";
import { useStickToEnd } from "./stick";
import { readable, shortInput, toolTitle } from "./tools";

/** What has been said and done, with the newest at the bottom. */
export function Conversation({ onAgain }: { onAgain: ((text: string) => void) | null }) {
  const items = useAssistantView((s) => s.items);
  const busy = useAssistantView((s) => s.busy);
  const asking = useAssistantView((s) => s.question !== null);
  const scroll = useRef<HTMLDivElement>(null);
  const { away, toEnd, look } = useStickToEnd(scroll, items);
  const last = items.at(-1);
  const asked = items.findLast((item) => item.kind === "user");
  const questions = items.filter((item) => item.kind === "user").length;
  // Whoever asks something wants to see the answer, wherever they were reading.
  useEffect(toEnd, [questions, toEnd]);
  // Between two pieces of the answer nothing shows that it goes on.
  const waiting = busy && !asking && last !== undefined && (last.kind === "user" || (last.kind === "tool" && last.output !== null));
  return (
    <div className={styles.conversation}>
      <div ref={scroll} className={styles.scroll} onScroll={look} role="log" aria-label="Conversation">
        {items.map((item, i) => (
          <Item key={i} item={item} current={busy && item === last} />
        ))}
        {waiting && (
          <p className={styles.waiting}>
            <StatusDot tone="accent" pulse>
              Waiting for the model
            </StatusDot>
          </p>
        )}
        {onAgain && last?.kind === "error" && !busy && asked?.kind === "user" && (
          <Button size="sm" className={styles.again} onClick={() => onAgain(asked.text)}>
            Ask again
          </Button>
        )}
      </div>
      {away && (
        <Button size="sm" icon={ArrowDownIcon} className={styles.toEnd} onClick={toEnd}>
          {busy ? "Follow the answer" : "To the end"}
        </Button>
      )}
    </div>
  );
}

const Item = memo(function Item({ item, current }: { item: AssistantItem; current: boolean }) {
  switch (item.kind) {
    case "user":
      return <p className={styles.user}>{item.text}</p>;
    case "assistant":
      return <Markdown text={item.text} />;
    case "thinking":
      return (
        <details className={styles.fold}>
          <summary>
            <ChevronRightIcon size={12} className={styles.chevron} />
            {current ? <StatusDot tone="accent" pulse>Thinking</StatusDot> : "Thoughts"}
          </summary>
          <p className={styles.thoughts}>{item.text}</p>
        </details>
      );
    case "tool":
      return <Tool tool={item} current={current} />;
    case "error":
      return (
        <Notice tone="danger">
          <Inline text={item.text} />
        </Notice>
      );
    case "note":
      return <p className={styles.note}>{item.text}</p>;
  }
});

function Tool({ tool: { name, input, output, failed }, current }: { tool: Extract<AssistantItem, { kind: "tool" }>; current: boolean }) {
  return (
    <div>
      <details className={styles.fold} data-failed={failed || undefined}>
        <summary>
          <ChevronRightIcon size={12} className={styles.chevron} />
          <span className={styles.tool}>{toolTitle(name)}</span>
          <span className={cx("num truncate", styles.input)}>{shortInput(input)}</span>
          {failed ? <ErrorIcon size={13} /> : output !== null ? <CheckIcon size={13} /> : current && <StatusDot tone="accent" pulse />}
        </summary>
        <dl className={styles.inside}>
          <dt>Input</dt>
          <dd>{input || "None"}</dd>
          <dt>Result</dt>
          <dd tabIndex={0}>{output === null ? (current ? "It is still running." : "It was stopped.") : readable(output)}</dd>
        </dl>
      </details>
      {failed && <p className={styles.reason}>{output}</p>}
    </div>
  );
}
