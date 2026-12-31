import { useEffect, useId, useState, type ReactNode } from "react";
import { useLatest } from "@studio/lib/dom";
import { Button, Dialog, ErrorIcon, TextField, toast, WarningIcon } from "@studio/ui";
import type { CommandResult } from "../api/types";
import styles from "./confirm.module.css";

/** Something that is not as it should be, for the operator to weigh. */
export interface NotReady {
  id: string;
  title: string;
  detail?: string;
  tone?: "warn" | "danger";
}

interface ConfirmWordProps {
  title: string;
  /** What has to be typed, in capital letters. */
  word: "ARM" | "DEPLOY" | (string & {});
  /** What the button does, as a verb: "Arm the rocket". */
  action: string;
  /** What will happen. */
  children?: ReactNode;
  /** What is not ready. An empty list is said to be empty. */
  notReady?: readonly NotReady[];
  /** Once this gives a reason, the question has become pointless: the dialog closes and says why. Usually `useRefusal(...)`. */
  pointless?: string | null;
  /** Runs the command with the word. The dialog closes when it worked, and otherwise shows what went wrong. */
  onConfirm: (word: string) => Promise<CommandResult>;
  onClose: () => void;
}

/**
 * Asks for a word before something that cannot be taken back. Enter does it once the word is right, and does nothing
 * before that; it never cancels. Render it only while it is open.
 */
export function ConfirmWord({ title, word, action, children, notReady, pointless = null, onConfirm, onClose }: ConfirmWordProps) {
  const id = useId();
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<string | null>(null);
  const right = text.trim() === word;
  const nearly = !right && text.trim().toUpperCase() === word;

  // While the command is under way, the board refuses a second one; that is no reason to close.
  const close = useLatest(onClose);
  useEffect(() => {
    if (pointless === null || busy) return;
    close.current();
    toast.info(`${title}: no longer possible`, { detail: pointless });
  }, [pointless, busy, title, close]);

  const confirm = async () => {
    if (!right || busy) return;
    setBusy(true);
    setFailure(null);
    const { ok, message } = await onConfirm(word);
    if (ok) return close.current();
    setFailure(message);
    setBusy(false);
  };
  return (
    <Dialog
      title={title}
      width={480}
      onClose={onClose}
      footer={
        <>
          <Button variant="quiet" onClick={onClose}>
            Cancel
          </Button>
          <Button type="submit" form={id} variant="danger" busy={busy} disabled={!right}>
            {action}
          </Button>
        </>
      }
    >
      <form
        id={id}
        className={styles.form}
        onSubmit={(event) => {
          event.preventDefault();
          void confirm();
        }}
      >
        {children && <div className={styles.about}>{children}</div>}
        {notReady && (
          <section className={styles.notReady} data-ready={notReady.length === 0 || undefined}>
            <h3 className="section">{notReady.length === 0 ? "All checks passed" : `Not ready, ${notReady.length} in all`}</h3>
            <ul>
              {notReady.map(({ id: key, title: what, detail, tone = "warn" }) => {
                const Shape = tone === "danger" ? ErrorIcon : WarningIcon;
                return (
                  <li key={key} data-tone={tone}>
                    <Shape size={14} />
                    <span>
                      <strong>{what}</strong>
                      {detail && <span className="dim"> {detail}</span>}
                    </span>
                  </li>
                );
              })}
            </ul>
          </section>
        )}
        <label className={styles.ask}>
          <span>
            Type <strong className="num">{word}</strong> and press Enter
          </span>
          <TextField data-autofocus mono value={text} onChange={setText} readOnly={busy} autoCapitalize="characters" aria-describedby={`${id}-note`} />
        </label>
        <p id={`${id}-note`} className={styles.note} data-failed={failure !== null || undefined} role="status">
          {failure ?? (nearly ? "In capital letters, please" : "")}
        </p>
      </form>
    </Dialog>
  );
}
