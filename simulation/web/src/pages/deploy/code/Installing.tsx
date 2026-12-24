import type { ReactNode } from "react";
import type { Installation, PolicyExport } from "../../../api/types";
import { sentence } from "../../../lib/format";
import { useMeta } from "../../../state/catalog";
import { Button, CopyIcon, IconButton, Notice, toast } from "../../../ui";
import type { Candidate } from "../board";
import styles from "../deploy.module.css";
import { CLASS_NAME } from "../page";
import { changedLines } from "./changes";
import { ClassName } from "./ClassName";
import { Code } from "./Listing";

export const copy = (text: string, what: string): void =>
  void navigator.clipboard.writeText(text).then(() => toast.success(`${what} copied`), (error: unknown) => toast.error("Could not copy", error));

interface InstallingProps {
  policy: Candidate;
  exported: PolicyExport;
  className: string;
  onRehearse: () => void;
}

/** What to do with the files: by hand, because nothing here writes into the firmware or talks to a board. */
export function Installing({ policy: { run, checkpoint }, exported: { files, report }, className, onRehearse }: InstallingProps) {
  const { data: meta } = useMeta();
  const { install, notes } = report;
  if (!install) return null;
  const there = install.existing.length;
  const source = `${meta?.runs}/${run.id}/checkpoints/${checkpoint}`; // in full, so that it does not matter where the terminal is
  const command = ["ember export", /\s/.test(source) ? `"${source}"` : source, "--install", ...(className === CLASS_NAME ? [] : ["--name", className]), ...(there > 0 ? ["--force"] : [])].join(" ");
  return (
    <aside className={styles.installing}>
      <h3>Into the firmware</h3>
      <p className="dim">Nothing here talks to a board. The files are for you to look at, to add and to flash.</p>
      <ol>
        <Step title="Add both files">
          <p>They belong next to the controllers that are there:</p>
          <CopyLine text={install.folder} what="Path" />
          {there > 0 && <Notice tone="warn">{install.existing.join(" and ")} {there > 1 ? "are" : "is"} there already. This export takes the place of the earlier one, unless its class has another name.</Notice>}
          <p>Or let Ember copy them, from a terminal:</p>
          <CopyLine text={command} what="Command" />
          <ClassName files={files.map((f) => f.name)} />
        </Step>
        <Step title="Let it steer">
          <Edits install={install} header={files[0]!.name} className={className} />
        </Step>
        <Step title="Let it fly here first">
          <p>A rehearsal flies main.cpp with these changes before anybody makes them.</p>
          <Button size="sm" onClick={onRehearse}>
            Rehearse a flight
          </Button>
        </Step>
        <Step title="Build and flash">
          <p>As you always do. What the servos make of the commands only shows on the bench.</p>
        </Step>
      </ol>
      {notes.length > 0 && (
        <>
          <h3>Worth knowing</h3>
          {notes.map((note) => (
            <Notice key={note} tone="warn">
              {sentence(note).replace(/\.?$/, ".")}
            </Notice>
          ))}
        </>
      )}
    </aside>
  );
}

const Step = ({ title, children }: { title: string; children: ReactNode }) => (
  <li>
    <h4>{title}</h4>
    {children}
  </li>
);

/** Something to put elsewhere. */
export const CopyLine = ({ text, what }: { text: string; what: string }) => (
  <div className={styles.copyLine}>
    <code>{text}</code>
    <IconButton icon={CopyIcon} size="sm" label={`Copy the ${what.toLowerCase()}`} onClick={() => copy(text, what)} />
  </div>
);

/** The changes to main.cpp. */
function Edits({ install: { edits }, header, className }: { install: Installation; header: string; className: string }) {
  if (edits === null) return <p>main.cpp looks different from what Ember knows, so it cannot name the lines. The comment at the top of {header} says what to change.</p>;
  if (edits.length === 0) return <p>Nothing else has to change: main.cpp lets a {className} steer already.</p>;
  return (
    <>
      <p>With these changes to src/main.cpp. The PID stays on board, but no longer steers.</p>
      <table className={styles.edits}>
        <tbody>
          {changedLines(edits).map(({ sign, line, text }) => (
            <tr key={`${sign}${line}`} data-sign={sign}>
              <td className={styles.lineNumber}>{line}</td>
              <td aria-label={sign === "+" ? "Add" : "Remove"}>{sign}</td>
              <td>
                <Code text={text.trim()} />
              </td>
              <td>{sign === "+" && <IconButton icon={CopyIcon} size="sm" label="Copy the line" onClick={() => copy(text.trim(), "Line")} />}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}
