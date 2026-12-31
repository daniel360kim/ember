import { useEffect, useRef, type ReactNode } from "react";
import { cx } from "@studio/lib/dom";
import { Button, ChevronLeftIcon, Notice } from "@studio/ui";
import type { Way } from "./session";
import styles from "./calibrate.module.css";

interface StepViewProps {
  way: Way;
  title: string;
  /** What to look at. */
  drawing: ReactNode;
  /** What somebody would see on the simulated rocket. */
  sight?: ReactNode;
  children: ReactNode;
  next?: {
    label: string;
    /** Why it does not go on yet. */
    unless?: string | null;
    /** Notes down what comes out of the step, before it goes on. */
    before?: () => void;
    /** Goes there instead of to the next step. */
    to?: string;
  };
  /** Another way to go on, before the primary button. */
  extra?: ReactNode;
}

/** One step: at the left what to look at, at the right what to do and what comes out of it, below the way on and back. */
export function StepView({ way, title, drawing, sight, children, next, extra }: StepViewProps) {
  const { steps, at, go, problem } = way;
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => heading.current?.focus({ preventScroll: true }), []);
  const index = steps.indexOf(at);
  const back = steps[index - 1];
  const blocked = next?.unless ?? null;
  return (
    <div className={styles.step}>
      <div className={styles.look}>
        <div className={styles.picture}>{drawing}</div>
        {sight}
      </div>
      <div className={styles.work}>
        <header>
          <span className="section">
            {at.group}, step {index + 1} of {steps.length}
          </span>
          <h2 ref={heading} tabIndex={-1}>
            {title}
          </h2>
        </header>
        {problem && <Notice tone="danger">{problem}</Notice>}
        {children}
      </div>
      <footer className={styles.footer}>
        {back && (
          <Button icon={ChevronLeftIcon} onClick={() => go(back.id)}>
            Back
          </Button>
        )}
        <span className={styles.reason} role="status">
          {blocked}
        </span>
        {extra}
        {next && (
          <Button
            variant="primary" disabled={blocked !== null}
            onClick={() => {
              next.before?.();
              go(next.to ?? steps[index + 1]!.id);
            }}
          >
            {next.label}
          </Button>
        )}
      </footer>
    </div>
  );
}

/** What a step is good for, in one or two sentences each. */
export const Words = ({ children }: { children: ReactNode }) => <div className={styles.words}>{children}</div>;

/** What comes out of a step, next to what the board has. `live` when the board says it. */
export function Outcome({ label, value, note, live = false, children }: { label: string; value: string; note?: ReactNode; live?: boolean; children?: ReactNode }) {
  return (
    <dl className={styles.outcome}>
      <dt className="section">{label}</dt>
      <dd>
        <span className={cx("num", live && "live", styles.result)}>{value}</span>
        {note && <span className="dim">{note}</span>}
      </dd>
      {children && <dd className={styles.about}>{children}</dd>}
    </dl>
  );
}
