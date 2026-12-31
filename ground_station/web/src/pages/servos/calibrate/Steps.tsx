import { cx } from "@studio/lib/dom";
import { CheckIcon } from "@studio/ui";
import type { Step } from "./plan";
import styles from "./calibrate.module.css";

export interface StepState {
  /** What came out of it: "96.5°". */
  result?: string;
  /** Worked out in this calibration, rather than taken from the board. */
  own?: boolean;
  /** Why it cannot be opened yet. */
  closed?: string | null;
}

/** All steps with what came out of them. Those that are possible already can be opened. */
export function Steps({ steps, at, stateOf, onOpen }: { steps: Step[]; at: Step; stateOf: (step: Step) => StepState; onOpen: (id: string) => void }) {
  return (
    <nav className={styles.steps} aria-label="Steps">
      {[...new Set(steps.map((s) => s.group))].map((group) => (
        <section key={group}>
          <h3 className="section">{group}</h3>
          <ol>
            {steps
              .filter((s) => s.group === group)
              .map((s) => {
                const { result, own, closed } = stateOf(s);
                return (
                  <li key={s.id}>
                    <button type="button" aria-current={s === at ? "step" : undefined} disabled={Boolean(closed)} title={closed ?? undefined} onClick={() => onOpen(s.id)}>
                      <span className={styles.mark}>{own && <CheckIcon size={12} />}</span>
                      <span className="truncate">{s.title}</span>
                      <span className={cx("num", styles.stepResult, own && styles.own)}>{result}</span>
                    </button>
                  </li>
                );
              })}
          </ol>
        </section>
      ))}
    </nav>
  );
}
