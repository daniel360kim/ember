import type { Schemas } from "../../../api/types";
import { sentence } from "../../../lib/format";
import { Button, StatusDot, SuccessIcon, tip, useCommands, type Tone } from "../../../ui";
import { useStartBatch } from "../batch/flown";
import type { Board } from "../board";
import { DownloadAll } from "../code/CodeView";
import { CopyLine } from "../code/Installing";
import { useChosen } from "../data";
import styles from "../deploy.module.css";
import { checksOf, verdictOn, type Check, type CheckState, type CheckView } from "./checks";
import { useEvidence } from "./evidence";

interface ChecksProps {
  board: Board;
  schemas: Schemas;
}

/** The checks that need flights: one with everything as planned, and many with everything varied. */
export function RunChecks({ board, schemas }: ChecksProps) {
  const { rehearsal, batch, flying } = useEvidence(board, schemas);
  const { choice, rehearsal: one, obstacle } = useChosen(board, schemas);
  const many = useStartBatch(board, schemas);
  const [missing, few] = [rehearsal === null || rehearsal instanceof Error, batch === null || batch instanceof Error];
  const busy = flying.one || flying.many || many.busy;
  const ready = obstacle === null && choice.conditions !== null;
  const run = () => {
    if (missing) one.start();
    if (few) many.start();
  };
  const over = !missing && !few;
  useCommands([{ id: "deploy.checks", section: "Deploy", title: "Run the open checks", icon: SuccessIcon, keys: "mod+enter", disabled: over || busy || !ready, run }]);
  if (over && !busy) return board.policy && <DownloadAll policy={board.policy} />;
  return (
    <span {...tip(obstacle ? sentence(obstacle) : `One flight with everything as planned, and ${many.flights} with everything varied`, { keys: obstacle ? undefined : "mod+enter" })}>
      <Button variant="primary" icon={SuccessIcon} busy={busy} disabled={!ready} onClick={run}>
        Run the open checks
      </Button>
    </span>
  );
}

const STATES: Record<CheckState, { tone: Tone; label: string }> = {
  fine: { tone: "ok", label: "Fine" }, look: { tone: "warn", label: "Look at this" }, open: { tone: "neutral", label: "Not checked" }, working: { tone: "accent", label: "Checking" },
};

/** Whether this can fly, line by line, each with what speaks for it. */
export function ChecksView({ board, schemas, onShow }: ChecksProps & { onShow: (view: CheckView) => void }) {
  const groups = checksOf(useEvidence(board, schemas));
  const { tone, title, text } = verdictOn(groups);
  return (
    <div className={styles.checks}>
      <header className={styles.verdict}>
        <div>
          <StatusDot tone={tone} pulse={tone === "accent"}>
            <strong>{title}</strong>
          </StatusDot>
          <p>{text}</p>
        </div>
      </header>
      {groups.map((group) => (
        <section key={group.title}>
          <h3 className="section">{group.title}</h3>
          <ul>
            {group.checks.map((check) => (
              <Line key={check.id} check={check} onShow={onShow} />
            ))}
          </ul>
        </section>
      ))}
    </div>
  );
}

const MORE: Record<CheckView, string> = { code: "Read it", flight: "Look at it", flights: "Look at them" };

function Line({ check: { title, state, grave, text, detail, code, view }, onShow }: { check: Check; onShow: (view: CheckView) => void }) {
  const { tone, label } = STATES[state];
  return (
    <li data-state={state}>
      <StatusDot tone={grave && state === "look" ? "danger" : tone} pulse={state === "working"}>
        {label}
      </StatusDot>
      <h4>{title}</h4>
      <p>
        <span {...tip(detail)}>{text}</span>{" "}
        {view && state !== "working" && state !== "open" && (
          <button type="button" className={styles.link} aria-label={`${MORE[view]}: ${title.toLowerCase()}`} onClick={() => onShow(view)}>
            {MORE[view]}
          </button>
        )}
      </p>
      {code && <CopyLine text={code} what="Line" />}
    </li>
  );
}
