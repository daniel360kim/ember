import { useEffect, useState, type KeyboardEvent } from "react";
import { cx } from "@studio/lib/dom";
import { clean } from "@studio/lib/units";
import { MinusIcon, NumberField, PlusIcon, tip } from "@studio/ui";
import { readTyped, stepped } from "@/domain/steps";
import styles from "./gains.module.css";

/** What the station accepts. */
const LIMITS = { min: 0, max: 100 };

interface GainFieldProps {
  label: string;
  value: number | null;
  /** Of a press or an arrow key; ten times as much with Shift, a tenth with Alt. */
  step: number;
  changed: boolean;
  onChange: (value: number) => void;
  /** Hears whether the field holds something that cannot be used. */
  onProblem: (problem: boolean) => void;
}

/** One gain: typed, or in steps. */
export function GainField({ label, value, step, changed, onChange, onProblem }: GainFieldProps) {
  const [unusable, setUnusable] = useState(false);
  useEffect(() => {
    if (!unusable) return;
    onProblem(true);
    return () => onProblem(false);
  }, [unusable, onProblem]);
  const move = (sign: 1 | -1, { shiftKey, altKey }: { shiftKey: boolean; altKey: boolean }) => {
    if (value === null) return;
    setUnusable(false);
    onChange(stepped(value, sign * step * (shiftKey ? 10 : altKey ? 0.1 : 1), LIMITS, {}).value);
  };
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key === "Escape") setUnusable(false);
    if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;
    // NumberField has steps of its own, which are too fine here.
    event.preventDefault();
    event.stopPropagation();
    move(event.key === "ArrowUp" ? 1 : -1, event);
  };
  const button = (sign: 1 | -1) => {
    const [Shape, word] = sign < 0 ? [MinusIcon, "less"] : [PlusIcon, "more"];
    return (
      <button
        type="button" className={styles.step} aria-label={`${label}: ${step} ${word}`} disabled={value === null} onClick={(event) => move(sign, event)}
        {...tip(`${step} ${word}. With Shift ${step * 10}, with Alt ${clean(step / 10)}.`)}
      >
        <Shape size={14} />
      </button>
    );
  };
  return (
    <div className={cx(styles.gainField, changed && styles.changed)} role="group" aria-label={label}>
      {button(-1)}
      <div onKeyDownCapture={onKeyDown} onInput={(event) => setUnusable(readTyped((event.target as HTMLInputElement).value, LIMITS, {}).problem !== null)}>
        <NumberField value={value} onChange={(next) => next !== null && onChange(next)} {...LIMITS} disabled={value === null} aria-label={label} />
      </div>
      {button(1)}
    </div>
  );
}
