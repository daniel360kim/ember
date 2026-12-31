import { useEffect, useId, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { cx } from "@studio/lib/dom";
import { Button, ErrorIcon, SuccessIcon, tip, toast, type ButtonProps } from "@studio/ui";
import { place } from "@studio/ui/floating";
import { api, errorMessage, NOT_RUNNING } from "../api/client";
import type { CommandName, CommandResult } from "../api/types";
import styles from "./commands.module.css";
import { useLiveStore } from "./store";

/** Asks the station to do something. Never throws: what went wrong is in the message. */
export async function run(name: CommandName, args: object = {}): Promise<CommandResult> {
  try {
    return await api.command(name, args);
  } catch (error) {
    return { ok: false, message: errorMessage(error) };
  }
}

/** Why a command would be refused now, or null. The server decides; this only knows when there is no server. */
export const useRefusal = (name: CommandName): string | null =>
  useLiveStore((s) => (s.server === "offline" ? NOT_RUNNING : s.state ? (s.state.can[name] ?? null) : "Waiting for the ground station program"));

/** How long a result stays where the button is, ms. */
const SHOWN = 6000;
/** What is answered faster than this shows no spinner, ms. It would only flicker. */
const PATIENCE = 200;

export interface CommandState {
  run: (args?: object) => Promise<CommandResult>;
  busy: boolean;
  refusal: string | null;
  /** What came of the last call, for a few seconds. */
  result: CommandResult | null;
}

/** One command with everything a control for it needs. */
export function useCommand(name: CommandName): CommandState {
  const refusal = useRefusal(name);
  const [calls, setCalls] = useState(0);
  const [result, setResult] = useState<CommandResult | null>(null);
  const mounted = useRef(true);
  useEffect(() => {
    mounted.current = true;
    return () => void (mounted.current = false);
  }, []);
  useEffect(() => {
    if (!result) return;
    const timer = setTimeout(() => setResult(null), SHOWN);
    return () => clearTimeout(timer);
  }, [result]);
  return {
    refusal,
    result,
    busy: calls > 0,
    run: async (args) => {
      setCalls((n) => n + 1);
      setResult(null);
      const answer = await run(name, args);
      if (mounted.current) {
        setCalls((n) => n - 1);
        setResult(answer);
      }
      return answer;
    },
  };
}

interface CommandButtonProps extends Omit<ButtonProps, "name" | "busy" | "onClick" | "disabled"> {
  name: CommandName;
  args?: object;
  /** Shows next to the button why it cannot be pressed, and what came of it. The room for that is kept free. */
  explain?: "below" | "beside" | boolean;
  /** Another reason not to press it now, which comes before those of the server: "Nothing has changed". */
  unless?: string | null;
  /** Hears of every outcome. */
  onResult?: (result: CommandResult) => void;
  children: ReactNode;
}

/**
 * A button for a command. When it would be refused it is disabled and says why; when it is done the outcome stands where
 * the button is. Failures are also put into a notice, because they must not be missed.
 */
export function CommandButton({ name, args, explain = false, unless = null, onResult, className, children, ...props }: CommandButtonProps) {
  const { run, busy, refusal, result } = useCommand(name);
  const anchor = useRef<HTMLSpanElement>(null);
  const id = useId();
  const reason = unless ?? refusal;
  /** The width of the button while it waits, which the spinner must not change. */
  const [waiting, setWaiting] = useState<number | null>(null);
  const press = async () => {
    if (busy) return;
    const button = anchor.current?.querySelector("button");
    let focused = false;
    const slow = setTimeout(() => {
      focused = button === document.activeElement;
      setWaiting(button?.offsetWidth ?? null);
    }, PATIENCE);
    const answer = await run(args);
    clearTimeout(slow);
    setWaiting(null);
    // A disabled button lets go of the keyboard.
    if (focused) requestAnimationFrame(() => document.activeElement === document.body && button?.focus());
    if (!answer.ok) toast.error(answer.message);
    onResult?.(answer);
  };
  // A disabled button sees no pointer, so the reason hangs on what is around it.
  const button = (
    <span ref={anchor} className={styles.anchor} {...tip(reason ?? undefined)}>
      <Button {...props} className={cx(styles.button, className)} style={{ ...props.style, ...(waiting !== null && { minWidth: waiting }) }} busy={waiting !== null} disabled={reason !== null} aria-describedby={explain ? id : undefined} onClick={() => void press()}>
        {children}
      </Button>
    </span>
  );
  if (!explain) {
    return (
      <>
        {button}
        {result && <ResultBubble anchor={anchor.current} result={result} />}
      </>
    );
  }
  return (
    <span className={cx(styles.explained, explain === "beside" && styles.beside)}>
      {button}
      <span id={id} className={styles.explanation} role="status">
        {result ? <ResultText result={result} /> : reason}
      </span>
    </span>
  );
}

/** "Armed", or what went wrong, with a mark that says which of the two it is. */
export function ResultText({ result: { ok, message } }: { result: CommandResult }) {
  const Mark = ok ? SuccessIcon : ErrorIcon;
  return (
    <span className={cx(styles.result, ok ? styles.ok : styles.failed)}>
      <Mark size={13} />
      {message}
    </span>
  );
}

/** The outcome below a button, laid over the page so that nothing moves. */
function ResultBubble({ anchor, result }: { anchor: HTMLElement | null; result: CommandResult }) {
  const ref = useRef<HTMLDivElement>(null);
  const [position, setPosition] = useState<CSSProperties>({ visibility: "hidden", left: 0, top: 0 });
  useEffect(() => {
    if (!anchor || !ref.current) return;
    const { width, height } = ref.current.getBoundingClientRect();
    setPosition(place(anchor.getBoundingClientRect(), { width, height }, { width: innerWidth, height: innerHeight }, { align: "center", gap: 6 }));
  }, [anchor, result]);
  return createPortal(
    <div ref={ref} className={styles.bubble} style={position} role="status">
      <ResultText result={result} />
    </div>,
    anchor?.closest("dialog") ?? document.body,
  );
}
