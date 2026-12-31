import { useId, useState, type KeyboardEvent, type ReactNode } from "react";
import { cx, isMac } from "@studio/lib/dom";
import { Button, KeyHint, NumberField, StatusDot, tip } from "@studio/ui";
import type { ServoName } from "@/api/types";
import { navigate } from "@/app/router";
import { CommandButton } from "@/live";
import { useServos, type Draft, type Hold, type Numbers } from "./hooks";
import styles from "./servos.module.css";

/** Puts the keyboard into the angle of a servo, or on what unlocks it. */
export function focusServo(servo: ServoName): void {
  const place = document.querySelector(`[data-servo="${servo}"]`);
  const target = place?.querySelector<HTMLElement>("[data-angle] input:not(:disabled)") ?? place?.querySelector<HTMLElement>("[data-angle] button:not(:disabled):not([tabindex='-1'])");
  target?.focus();
  place?.scrollIntoView({ block: "nearest" });
}

interface ServoCardProps<N extends Numbers> {
  servo: ServoName;
  /** Where it is plugged in. */
  connector: string;
  title: string;
  about: string;
  /** What the servo is doing, in a word or two. */
  state: ReactNode;
  /** Something is wrong that must not be overlooked. */
  alarm?: boolean;
  draft: Draft<N>;
  hold: Hold;
  /** Exact control of the angle. */
  children: ReactNode;
  /** Fields that are shown after "Edit numbers". */
  numbers: ReactNode;
  scale: ReactNode;
}

/** One servo: moving it on the left, its limits on the right, and both on a scale. */
export function ServoCard<N extends Numbers>({ servo, connector, title, about, state, alarm, draft, hold, children, numbers, scale }: ServoCardProps<N>) {
  const servos = useServos();
  const { storable } = servos;
  const { saved } = servos[servo];
  const calibrated = servos[servo].calibrated;
  const [editing, setEditing] = useState(false);
  const { now, changes, edit, undo } = draft;
  const limit = (which: "low" | "high") => {
    const angle = hold.here();
    if (angle !== null) edit({ [which]: angle } as Partial<N>);
  };
  const onKeyDown = (event: KeyboardEvent<HTMLElement>) => {
    const target = event.target as HTMLElement;
    // What asks for the word DEPLOY is part of the card as well, and needs all its letters.
    if (target.closest("dialog")) return;
    const key = event.key.toLowerCase();
    if (key === "s" && (isMac ? event.metaKey : event.ctrlKey)) {
      // Never the dialog of the browser for saving the page.
      event.preventDefault();
      event.currentTarget.querySelector<HTMLElement>("button[type=submit]:not(:disabled)")?.click();
    } else if ((key === "l" || key === "u") && !event.ctrlKey && !event.metaKey && !event.altKey && target.matches("[data-angle] input")) {
      event.preventDefault();
      event.stopPropagation();
      limit(key === "l" ? "low" : "high");
    }
  };
  return (
    <section className={styles.card} data-servo={servo} data-alarm={alarm || undefined} aria-label={title} onKeyDownCapture={onKeyDown}>
      <header className={styles.cardHead}>
        <span className={cx("num", styles.connector)}>{connector}</span>
        <h3>{title}</h3>
        <span className={cx("truncate", styles.about)}>{about}</span>
        <span className={styles.state}>{state}</span>
        <span className={styles.calibrated}>
          <StatusDot tone={!storable ? "neutral" : calibrated ? "ok" : "warn"}>{!storable ? "Built into the firmware" : calibrated ? "Calibrated" : "Not calibrated"}</StatusDot>
        </span>
        <Button size="sm" variant={storable && !calibrated ? "default" : "quiet"} onClick={() => navigate("servos", ["calibrate", servo === "chute" ? "chute" : "nozzle"])}>
          Calibrate
        </Button>
      </header>
      <div className={styles.cardBody}>
        <div data-angle>
          {children}
        </div>
        <form className={styles.numbers} onSubmit={(event) => event.preventDefault()}>
          <h4 className="section">
            Limits
            {changes ? <span className={styles.unsaved}>Not saved yet</span> : <span className={styles.hold}>{storable ? "hold in tests and in flight" : "hold only in tests from here"}</span>}
          </h4>
          <NumberRow label="Lower" value={now.low} edited={changes?.low !== undefined} whole={!storable} keys="L" onHere={() => limit("low")} onChange={(low) => edit({ low } as Partial<N>)} />
          <NumberRow label="Upper" value={now.high} edited={changes?.high !== undefined} whole={!storable} keys="U" onHere={() => limit("high")} onChange={(high) => edit({ high } as Partial<N>)} />
          {editing && numbers}
          <div className={styles.save}>
            <CommandButton
              name="save_servo" type="submit" variant={changes ? "primary" : "default"} args={{ servo, ...changes }} explain="beside"
              unless={changes ? null : !storable ? "Kept on this computer" : saved ? "As on the board" : "Defaults of the firmware"}
            >
              Save
            </CommandButton>
            {changes && (
              <Button variant="quiet" onClick={undo}>
                Undo
              </Button>
            )}
            <Button size="sm" variant="quiet" className={styles.edit} aria-expanded={editing} onClick={() => setEditing(!editing)}>
              {editing ? "Hide numbers" : "Edit numbers"}
            </Button>
          </div>
        </form>
        <div className={styles.scaleRow}>{scale}</div>
      </div>
    </section>
  );
}

interface NumberRowProps {
  label: string;
  value: number;
  edited: boolean;
  onChange: (value: number) => void;
  /** Takes the angle at which the servo stands now. */
  onHere?: () => void;
  /** Key that does the same while the angle is being typed. */
  keys?: string;
  min?: number;
  max?: number;
  unit?: string;
  whole?: boolean;
  /** Why it cannot be changed. */
  locked?: string | null;
  children?: ReactNode;
}

/** An exact number of a servo, and a button that takes over where the servo stands. */
export function NumberRow({ label, value, edited, onChange, onHere, keys, min = 0, max = 180, unit = "deg", whole, locked = null, children }: NumberRowProps) {
  const id = useId();
  return (
    <div className={styles.row} data-edited={edited || undefined} {...tip(locked ?? undefined)}>
      <label htmlFor={id}>{label}</label>
      <NumberField id={id} value={value} min={min} max={max} integer={whole} meta={{ unit }} disabled={locked !== null} onChange={(v) => v !== null && onChange(v)} />
      {onHere && (
        <Button size="sm" disabled={locked !== null} aria-label={`${label}: set here`} {...tip("Takes the angle at which the servo stands now", { keys: keys?.toLowerCase() })} onClick={onHere}>
          Set here
          {keys && <KeyHint keys={keys} />}
        </Button>
      )}
      {children}
    </div>
  );
}
