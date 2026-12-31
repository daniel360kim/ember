import { useEffect, useState } from "react";
import { Button, CloseIcon, confirm, IconButton, tip } from "@studio/ui";
import { api, errorMessage, NOT_RUNNING } from "../api/client";
import { useAssistantView, useBoard, useStaleness } from "../live";
import { Composer, useDraft } from "./Composer";
import { Conversation } from "./Conversation";
import styles from "./drawer.module.css";
import { Question } from "./Question";
import { Setup, useSetup } from "./Setup";

/**
 * The assistant, on the right of every page. Mounted by the shell while it is open. The conversation is with the station: it
 * goes on while the drawer is closed.
 */
export function Drawer({ onClose }: { onClose: () => void }) {
  const setup = useSetup();
  const empty = useAssistantView((s) => s.items.length === 0);
  const question = useAssistantView((s) => s.question);
  const off = useStaleness().state === "off";
  const [problem, setProblem] = useState<string | null>(null);
  const [clearing, setClearing] = useState(false);
  useEffect(() => setProblem(null), [off]);
  const ready = !off && setup?.ready === true;

  const attempt = async (work: () => Promise<void>): Promise<boolean> => {
    setProblem(null);
    try {
      await work();
      return true;
    } catch (error) {
      setProblem(errorMessage(error));
      return false;
    }
  };
  const say = async (text: string) => {
    const { text: draft } = useDraft.getState();
    if (draft.trim() === text) useDraft.setState({ text: "" });
    // What could not be sent is not lost, unless somebody has begun to write something else.
    if (!(await attempt(() => api.assistant.say(text))) && !useDraft.getState().text) useDraft.setState({ text });
  };
  const clear = async () => {
    if (!(await confirm({ title: "Start a new conversation?", message: "This one is deleted. What it did to the board stays as it is.", action: "New conversation" }))) return;
    setClearing(true);
    await attempt(api.assistant.reset);
    setClearing(false);
  };
  return (
    <aside className={styles.drawer} aria-label="Assistant">
      <header className={styles.header}>
        <h2>Assistant</h2>
        <span className={styles.model} {...tip(setup?.label && `Answers come from the model ${setup.label}`)}>
          {setup?.label}
        </span>
        {!empty && (
          <Button size="sm" variant="quiet" busy={clearing} disabled={off} onClick={() => void clear()}>
            New conversation
          </Button>
        )}
        <IconButton icon={CloseIcon} label="Close" size="sm" onClick={onClose} />
      </header>
      {empty ? setup?.ready !== false && <FirstQuestions onAsk={(text) => void say(text)} disabled={!ready} /> : <Conversation onAgain={ready ? (text) => void say(text) : null} />}
      {question && <Question key={question.id} question={question} />}
      {setup?.problem ? (
        <Setup problem={setup.problem} />
      ) : (
        <Composer onSend={(text) => void say(text)} onStop={() => void attempt(api.assistant.stop)} problem={off ? NOT_RUNNING : problem} />
      )}
    </aside>
  );
}

/** What one could ask, while nothing has been said. */
function FirstQuestions({ onAsk, disabled }: { onAsk: (text: string) => void; disabled: boolean }) {
  const broken = useBoard((b) => b.phase === "ERROR") ?? false;
  const questions = [
    broken ? "Why is the board in ERROR?" : "Is everything ready for a flight?", "Explain my last flight", "Does the gyro hold still?", "What has happened in the last minutes?",
  ];
  return (
    <div className={styles.first}>
      <p>It sees what the ground station sees and can carry out its commands. It asks you before it arms, moves the parachute servo, or changes gains or a calibration.</p>
      <ul>
        {questions.map((text) => (
          <li key={text}>
            <button type="button" disabled={disabled} onClick={() => onAsk(text)}>
              {text}
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
