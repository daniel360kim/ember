import type { ReactNode } from "react";
import { cx } from "@studio/lib/dom";
import { ErrorIcon, InfoIcon, SuccessIcon, WarningIcon, type Tone } from "@studio/ui";
import type { TestInfo } from "@/api/types";
import { CommandButton, useBoard, useLive, useRefusal } from "@/live";
import styles from "./preflight.module.css";
import { readinessOf } from "./readiness";
import { hasPassed, stateOf } from "./selftests";

const ICONS = { ok: SuccessIcon, warn: WarningIcon, danger: ErrorIcon } as Partial<Record<Tone, typeof InfoIcon>>;

/** The whole page in a line, to be read at a glance. A board in ERROR has only one thing to say, and says it here. */
export function Summary() {
  const phase = useBoard((b) => b.phase);
  const problem = useBoard((b) => b.problem);
  const checks = useLive((s) => s.checks);
  const tests = useLive((s) => s.tests.list);
  const refusal = useRefusal("arm");
  if (!checks || !tests) return null;
  if (problem) return <Fault title={problem.title} detail={problem.detail} />;

  const { title, tone, text } = readinessOf({ phase }, refusal, checks);
  const Shape = ICONS[tone] ?? InfoIcon;
  const passed = tests.filter(hasPassed).length;
  const done = checks.manual.filter((m) => m.done).length;
  return (
    <section className={styles.summary} data-tone={tone} aria-label="Summary">
      <Shape size={30} strokeWidth={1.3} />
      <div className={styles.verdict} role="status">
        <h2>{title}</h2>
        <p>{text}</p>
      </div>
      <dl className={styles.counts}>
        <Count label="Failed" tone={checks.fail > 0 ? "danger" : undefined}>
          {checks.fail}
        </Count>
        <Count label="To look at" tone={checks.warn > 0 ? "warn" : undefined}>
          {checks.warn}
        </Count>
        {checks.overridden > 0 && (
          <Count label="Overridden" tone="warn">
            {checks.overridden}
          </Count>
        )}
        <Count label="Self tests">
          {passed}
          <small>/{tests.length}</small>
        </Count>
        <Count label="Your list">
          {done}
          <small>/{checks.manual.length}</small>
        </Count>
      </dl>
    </section>
  );
}

function Count({ label, tone, children }: { label: string; tone?: "warn" | "danger"; children: ReactNode }) {
  return (
    <div data-tone={tone}>
      <dt className="section">{label}</dt>
      <dd className="num">{children}</dd>
    </div>
  );
}

/** Which sensor does not answer, what the board says about both, and what to do. */
function Fault({ title, detail }: { title: string; detail: string }) {
  const ids = useLive((s) => (s.checks.auto.find((c) => c.id === "sensors")?.action?.args?.["ids"] ?? []) as number[]) ?? [];
  const tests = useLive((s) => s.tests);
  if (!tests) return null;
  return (
    <section className={cx(styles.summary, styles.fault)} data-tone="danger" aria-label="Fault">
      <ErrorIcon size={34} strokeWidth={1.3} />
      <div className={styles.verdict} role="alert">
        <h2>{title}</h2>
        <p>{detail}</p>
      </div>
      {ids.length > 0 && (
        <div className={styles.sensors}>
          <ul>
            {tests.list.filter((t) => ids.includes(t.id)).map((test) => (
              <Sensor key={test.id} test={test} {...stateOf(test, tests)} />
            ))}
          </ul>
          <CommandButton name="run_tests" args={{ ids }}>
            Ask both again
          </CommandButton>
        </div>
      )}
    </section>
  );
}

const ANSWERS: Record<string, string> = { Passed: "Answers", Failed: "Does not answer", "Not run": "Not asked yet" };

function Sensor({ test, word, tone }: { test: TestInfo; word: string; tone: Tone }) {
  return (
    <li data-tone={tone}>
      <span>{test.title}</span>
      <strong>{ANSWERS[word] ?? word}</strong>
      <span className="num">{test.detail}</span>
    </li>
  );
}
