import { useState } from "react";
import { cx } from "@studio/lib/dom";
import { Button, Panel, PlayIcon, Progress, StopIcon, tip, useCommands } from "@studio/ui";
import type { TestInfo, Tests } from "@/api/types";
import { CommandButton, run, useLive, useRefusal } from "@/live";
import styles from "./preflight.module.css";
import { actuatorOf, countsAgainst, grouped, hasFailed, hasPassed, isAsking, stateOf } from "./selftests";

/** How far the tests have come that were started together. */
function useBatch({ running, queue }: Pick<Tests, "running" | "queue">): { done: number; total: number } {
  const [batch, setBatch] = useState<readonly number[]>([]);
  const going = running === null || queue.includes(running) ? queue : [running, ...queue];
  const next = going.length === 0 ? [] : [...new Set([...batch, ...going])];
  if (next.length !== batch.length) setBatch(next);
  return { done: next.length - going.length, total: next.length };
}

/** The tests that are built into the board. Those that move or sound something are started one by one, and need a person to say whether they worked. */
export function TestsPanel() {
  const tests = useLive((s) => s.tests);
  const refusal = useRefusal("run_tests");
  const quiet = tests?.list.filter((t) => !t.actuator).map((t) => t.id) ?? [];
  const going = tests !== null && (tests.running !== null || tests.queue.length > 0);
  useCommands([
    {
      id: "preflight.tests", section: "Preflight", title: "Run all self tests that move nothing", icon: PlayIcon, disabled: refusal !== null || going,
      run: () => void run("run_tests", { ids: quiet }),
    },
  ]);
  const batch = useBatch(tests ?? { running: null, queue: [] });
  if (!tests) return null;

  const now = tests.list.find((t) => t.id === tests.running);
  const passed = tests.list.filter(hasPassed).length;
  const failed = tests.list.filter(countsAgainst).length;
  // Where "Show them" of the check leads: to what has failed, else to what waits for an answer or has not run.
  const first = tests.list.find(countsAgainst) ?? tests.list.find(isAsking) ?? tests.list.find((t) => !hasPassed(t));
  return (
    <Panel
      title="Self tests"
      meta={going ? `${batch.done} of ${batch.total} done` : `${passed} of ${tests.list.length} passed${failed > 0 ? `, ${failed} failed` : ""}`}
      flush
      actions={
        going ? (
          <CommandButton name="stop_tests" size="sm" icon={StopIcon} unless={tests.queue.length === 0 ? "This is the last one. It ends by itself." : null}>
            Stop
          </CommandButton>
        ) : (
          <CommandButton name="run_tests" args={{ ids: quiet }} size="sm" icon={PlayIcon}>
            Run all
          </CommandButton>
        )
      }
    >
      <div className={styles.progress} aria-hidden={!going}>
        {going && <Progress value={batch.total ? batch.done / batch.total : null} label={now ? `Testing: ${now.title}` : "Testing"} />}
      </div>
      {refusal !== null && <p className={styles.reason}>{refusal}</p>}
      {grouped(tests.list).map(({ name, tests: members }) => (
        <section key={name} className={styles.testGroup}>
          <h3 className="section">{name}</h3>
          {name === "Actuators" && <p className={styles.groupNote}>These move or sound something, so “Run all” leaves them out. The board cannot tell whether they worked. You can.</p>}
          <ul>
            {members.map((test) => (
              <TestRow key={test.id} test={test} tests={tests} refused={refusal !== null} first={test === first} />
            ))}
          </ul>
        </section>
      ))}
    </Panel>
  );
}

interface TestRowProps {
  test: TestInfo;
  tests: Tests;
  /** No test can be started now. The panel says why. */
  refused: boolean;
  /** Where the page scrolls to when somebody asks for what is not in order. */
  first: boolean;
}

function TestRow({ test, tests, refused, first }: TestRowProps) {
  const [warned, setWarned] = useState(false);
  const { word, tone } = stateOf(test, tests);
  const busy = tests.running === test.id || tests.queue.includes(test.id);
  const answered = test.verdict !== null && test.detail !== "";
  // A refusal is a sentence of the station, everything else is what the board says.
  const ofBoard = answered && test.verdict !== "refused" && test.verdict !== "lost";
  const { warning, action, question } = actuatorOf(test);
  const unpowered = useLive((s) => s.servos.powered === false);
  return (
    <li className={styles.test} data-tone={tone} data-first={first || undefined}>
      <span className={styles.testDot} data-pulse={tests.running === test.id || undefined} />
      <strong {...tip(answered ? test.about : undefined)}>{test.title}</strong>
      <span className={styles.testWord}>{word}</span>
      {test.actuator ? (
        <Button size="sm" variant="quiet" icon={PlayIcon} aria-label={`Run: ${test.title}`} aria-expanded={warned} disabled={busy || refused} onClick={() => setWarned(!warned)}>
          Run
        </Button>
      ) : (
        <CommandButton
          name="run_tests" args={{ ids: [test.id] }} size="sm" variant="quiet" icon={PlayIcon} aria-label={`Run: ${test.title}`}
          unless={busy ? "It is running, or its turn comes." : null}
        >
          Run
        </CommandButton>
      )}
      <p className={cx(styles.answer, ofBoard && "num live")}>{answered ? test.detail : test.about}</p>
      {hasFailed(test) && test.verdict !== "refused" && <p className={styles.todo}>{test.help}</p>}
      {warned && !busy && !refused && (
        <div className={styles.ask} data-tone="warn">
          <p>
            {warning}
            {unpowered && test.id === 8 && <strong> The servos have no power now, so nothing will move. Connect the battery first.</strong>}
          </p>
          <div>
            <CommandButton name="run_tests" args={{ ids: [test.id] }} size="sm" onResult={({ ok }) => setWarned(!ok)}>
              {action}
            </CommandButton>
            <Button size="sm" variant="quiet" onClick={() => setWarned(false)}>
              Cancel
            </Button>
          </div>
        </div>
      )}
      {isAsking(test) && !warned && (
        <div className={styles.ask} data-tone="accent" role="group" aria-label={question}>
          <p>{question}</p>
          <div>
            <CommandButton name="test_seen" args={{ id: test.id, seen: true }} size="sm">
              Yes
            </CommandButton>
            <CommandButton name="test_seen" args={{ id: test.id, seen: false }} size="sm">
              No
            </CommandButton>
          </div>
        </div>
      )}
    </li>
  );
}
