import { useRef, useState } from "react";
import type { VehicleSpec } from "../../api/specs";
import { plural } from "../../lib/format";
import { Button, Notice, Popover, WarningIcon } from "../../ui";
import styles from "./design.module.css";
import type { Notes } from "./notes";
import { nameOf } from "./places";

interface ChecksProps {
  spec: VehicleSpec;
  notes: Notes;
  onSelect: (path: string) => void;
}

const entries = (notes: Notes, tone: "warn" | "danger") => [...notes].flatMap(([path, list]) => list.filter((n) => n.tone === tone).map((n) => ({ path, text: n.text })));

/** Warnings of the server about the whole vehicle, one click away from what they are about. */
export function Checks({ spec, notes, onSelect }: ChecksProps) {
  const button = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  const warnings = entries(notes, "warn");
  if (warnings.length === 0) return null;
  return (
    <>
      <Button ref={button} size="sm" variant="quiet" className={styles.checks} aria-haspopup="dialog" aria-expanded={open} onClick={() => setOpen(!open)}>
        <WarningIcon size={14} />
        {warnings.length} to check
      </Button>
      {open && (
        <Popover anchor={button.current} align="end" className={styles.checkList} onClose={() => setOpen(false)}>
          {warnings.map(({ path, text }) => (
            <button key={path + text} type="button" className={styles.check} onClick={() => (setOpen(false), onSelect(path))}>
              <span>{nameOf(spec, path)}</span>
              <span className="dim">{text}</span>
            </button>
          ))}
        </Popover>
      )}
    </>
  );
}

const FEW = 3;

/** Why the design cannot be used as it is. Laid over the last shape that could. */
export function Problems({ spec, notes, onSelect }: ChecksProps) {
  const problems = entries(notes, "danger");
  if (problems.length === 0) return null;
  return (
    <div className={styles.problems}>
      <Notice tone="danger">
        This design cannot be used yet. The last one that could is shown.
        {problems.slice(0, FEW).map(({ path, text }) => (
          <button key={path + text} type="button" className={styles.problem} onClick={() => onSelect(path)}>
            <span>{nameOf(spec, path)}</span> <span className="dim">{text}</span>
          </button>
        ))}
        {problems.length > FEW && <p className="dim">and {plural(problems.length - FEW, "more problem")}</p>}
      </Notice>
    </div>
  );
}
