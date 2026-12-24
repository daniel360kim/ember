import { useRef, useState, type KeyboardEvent } from "react";
import type { ControllerSpec } from "../../../api/types";
import { Button, CheckIcon, ChevronDownIcon, Popover } from "../../../ui";
import { useListKeys } from "../../../ui/useListKeys";
import styles from "../control.module.css";
import { kindOf, KINDS, type Kind } from "./kinds";

/** Chooses the kind of controller from a list that says what each of them does and when to use it. */
export function KindPicker({ value, onChange }: { value: ControllerSpec; onChange: (kind: Kind) => void }) {
  const button = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  const kind = kindOf(value);
  const pick = (next: Kind) => {
    setOpen(false);
    button.current?.focus();
    if (next !== kind) onChange(next);
  };
  return (
    <>
      <Button ref={button} className={styles.kind} aria-haspopup="listbox" aria-expanded={open} aria-label={`Controller: ${kind?.name ?? "none"}`} onClick={() => setOpen(!open)}>
        <span>{kind?.name ?? "None"}</span>
        <ChevronDownIcon size={14} />
      </Button>
      {open && (
        <Popover anchor={button.current} onClose={() => setOpen(false)} className={styles.kinds}>
          <KindList value={kind} onPick={pick} onLeave={() => setOpen(false)} />
        </Popover>
      )}
    </>
  );
}

function KindList({ value, onPick, onLeave }: { value: Kind | null; onPick: (kind: Kind) => void; onLeave: () => void }) {
  const { active, setActive, listRef, onKeyDown } = useListKeys({ count: KINDS.length, onPick: (i) => onPick(KINDS[i]!), initial: value ? KINDS.indexOf(value) : 0 });
  const keys = (event: KeyboardEvent) => {
    if (event.key === "Tab") onLeave();
    else onKeyDown(event);
  };
  return (
    <div ref={listRef} role="listbox" aria-label="Controller" tabIndex={-1} data-autofocus className={styles.kindList} aria-activedescendant={`kind-${active}`} onKeyDown={keys}>
      {KINDS.map((kind, i) => (
        <div
          key={kind.id} id={`kind-${i}`} role="option" aria-selected={kind === value} data-index={i} data-active={i === active || undefined}
          className={styles.kindOption} onPointerMove={() => setActive(i)} onClick={() => onPick(kind)}
        >
          <span className={styles.kindCheck}>{kind === value && <CheckIcon size={14} />}</span>
          <strong>{kind.name}</strong>
          <p>{kind.about}</p>
          <p>{kind.use}</p>
        </div>
      ))}
    </div>
  );
}
