import type { ReactNode } from "react";
import { create } from "zustand";
import { Button, type ButtonVariant } from "./Button";
import { Dialog } from "./Dialog";
import styles from "./dialog.module.css";

export interface Choice<T extends string> {
  id: T;
  label: string;
  variant?: ButtonVariant;
}

interface Question {
  title: string;
  message: ReactNode;
  choices: Choice<string>[];
  answer: (id: string | null) => void;
}

const useQuestion = create<{ question: Question | null }>(() => ({ question: null }));

/** Asks a question with several answers. Resolves to null when the dialog is dismissed. */
export function ask<T extends string>(title: string, message: ReactNode, choices: Choice<T>[]): Promise<T | null> {
  return new Promise((resolve) => {
    useQuestion.getState().question?.answer(null);
    useQuestion.setState({
      question: {
        title,
        message,
        choices,
        answer: (id) => {
          useQuestion.setState({ question: null });
          resolve(id as T | null);
        },
      },
    });
  });
}

interface ConfirmOptions {
  title: string;
  message: ReactNode;
  /** What will happen, as a verb: "Delete run". */
  action: string;
  danger?: boolean;
}

/** `if (await confirm({ title, message, action: "Delete" })) ...` */
export async function confirm({ title, message, action, danger }: ConfirmOptions): Promise<boolean> {
  return (await ask(title, message, [{ id: "yes", label: action, variant: danger ? "danger" : "default" }])) === "yes";
}

/** Draws the question asked last. Mounted once by the shell. */
export function ConfirmDialog() {
  const question = useQuestion((s) => s.question);
  if (!question) return null;
  const { title, message, choices, answer } = question;
  return (
    <Dialog
      title={title}
      width={440}
      onClose={() => answer(null)}
      footer={
        <>
          <Button variant="quiet" onClick={() => answer(null)}>
            Cancel
          </Button>
          {choices.map((choice) => (
            <Button key={choice.id} variant={choice.variant} onClick={() => answer(choice.id)}>
              {choice.label}
            </Button>
          ))}
        </>
      }
    >
      <div className={styles.message}>{message}</div>
    </Dialog>
  );
}
