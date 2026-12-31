import { useLayoutEffect, useRef, type KeyboardEvent } from "react";
import { create } from "zustand";
import { ArrowUpIcon, Button, StopIcon } from "@studio/ui";
import { useSettings } from "../app/settings";
import { useAssistantView } from "../live";
import styles from "./drawer.module.css";

/** What is being written. It outlives the drawer, which may be closed to look at the page below. */
export const useDraft = create<{ text: string }>(() => ({ text: "" }));

/** px; what is longer scrolls. */
const TALLEST = 168;

// Whoever opens the drawer wants to write. When it is open already as the page loads, the keyboard belongs to the page.
let opened = false;
useSettings.subscribe((now, before) => {
  if (now.assistant && !before.assistant) opened = true;
});

interface ComposerProps {
  onSend: (text: string) => void;
  onStop: () => void;
  /** What did not work about the last message, or why none can be sent. */
  problem: string | null;
}

/** Enter sends and Shift+Enter begins a new line. While the answer is being written, one can write but not send. */
export function Composer({ onSend, onStop, problem }: ComposerProps) {
  const field = useRef<HTMLTextAreaElement>(null);
  const text = useDraft((s) => s.text);
  const busy = useAssistantView((s) => s.busy);
  useLayoutEffect(() => {
    if (opened) field.current?.focus();
    opened = false;
  }, []);
  useLayoutEffect(() => {
    const element = field.current!;
    element.style.height = "auto";
    element.style.height = `${Math.min(element.scrollHeight + 2, TALLEST)}px`; // 2 for the border
  }, [text]);
  const send = () => {
    if (busy || !text.trim()) return;
    onSend(text.trim());
    field.current?.focus();
  };
  const onKeyDown = (event: KeyboardEvent) => {
    // Enter also ends the choice of a character in some languages.
    if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing) return;
    event.preventDefault();
    send();
  };
  return (
    <div className={styles.composer}>
      {problem && (
        <p className={styles.reason} role="alert">
          {problem}
        </p>
      )}
      <div className={styles.field}>
        <textarea
          ref={field} rows={1} value={text} placeholder="Ask about the rocket" aria-label="Message to the assistant"
          onChange={(event) => useDraft.setState({ text: event.target.value })} onKeyDown={onKeyDown}
        />
        {busy ? (
          <Button icon={StopIcon} onClick={onStop}>
            Stop
          </Button>
        ) : (
          <Button icon={ArrowUpIcon} disabled={!text.trim()} onClick={send}>
            Send
          </Button>
        )}
      </div>
    </div>
  );
}
