import { useId, useState } from "react";
import { Button, WarningIcon } from "@studio/ui";
import { api, errorMessage } from "../api/client";
import type { AssistantView, CommandResult } from "../api/types";
import { ConfirmWord } from "../domain/ConfirmWord";
import styles from "./drawer.module.css";

type Asked = NonNullable<AssistantView["question"]>;

/** What the model wants to do and the operator has to allow. It stays in view until it is answered; the server refuses a wrong word. */
export function Question({ question: { id, title, detail, word } }: { question: Asked }) {
  const heading = useId();
  const [typing, setTyping] = useState(false);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const answer = async (ok: boolean, typed?: string): Promise<CommandResult> => {
    setBusy(true);
    setProblem(null);
    try {
      await api.assistant.answer(id, ok, typed);
      return { ok: true, message: "" };
    } catch (error) {
      const message = errorMessage(error);
      setProblem(message);
      return { ok: false, message };
    } finally {
      setBusy(false);
    }
  };
  return (
    <section className={styles.question} data-word={word !== null || undefined} aria-labelledby={heading} role="alert">
      <p className={styles.wants}>
        <WarningIcon size={15} />
        The assistant wants to do this and needs your answer
      </p>
      <h3 id={heading}>{title}</h3>
      <p className={styles.detail}>{detail}</p>
      {problem && !typing && <p className={styles.reason}>{problem}</p>}
      <div className={styles.answers}>
        <Button disabled={busy} onClick={() => void answer(false)}>
          Don't allow
        </Button>
        <Button variant={word === null ? "default" : "danger"} disabled={busy} onClick={() => (word === null ? void answer(true) : setTyping(true))}>
          {word === null ? "Allow" : `Type ${word} to allow`}
        </Button>
      </div>
      {typing && word !== null && (
        <ConfirmWord title={title} word={word} action="Allow" onConfirm={(typed) => answer(true, typed)} onClose={() => setTyping(false)}>
          <span className={styles.detail}>{detail}</span>
        </ConfirmWord>
      )}
    </section>
  );
}
