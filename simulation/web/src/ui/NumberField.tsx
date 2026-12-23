import { useRef, useState, type KeyboardEvent, type PointerEvent, type Ref } from "react";
import { cx } from "../lib/dom";
import { displayUnit, parseQuantity, unitLabel, type UnitMeta } from "../lib/units";
import styles from "./field.module.css";
import { nudge, numberText, rangeProblem, stepFor, type Range } from "./number";

export interface NumberFieldProps extends Range {
  /** Stored value, SI. */
  value: number | null | undefined;
  onChange: (value: number | null) => void;
  /** Unit annotations of the schema or channel; typed numbers are in the display unit. */
  meta?: UnitMeta;
  /** An empty field means null instead of being refused. */
  nullable?: boolean;
  /** Leaves out the unit behind the number, where a column heading shows it. */
  hideUnit?: boolean;
  /** Significant digits shown while the field is not being edited. */
  digits?: number;
  /** What an empty field stands for. */
  placeholder?: string;
  size?: "md" | "sm";
  invalid?: boolean;
  disabled?: boolean;
  id?: string;
  "aria-label"?: string;
  "aria-describedby"?: string;
  className?: string;
  ref?: Ref<HTMLInputElement>;
}

/** Pointer travel per step while scrubbing, px. */
const PIXELS_PER_STEP = 4;
const SCRUB_THRESHOLD = 3;

const factor = (event: { shiftKey: boolean; altKey: boolean }) => (event.shiftKey ? 10 : event.altKey ? 0.1 : 1);

/**
 * A number with a unit. Type a value, optionally in another unit ("1.6 in" into a
 * millimetre field), use the arrow keys, or drag sideways while the field is not focused.
 * Shift makes steps ten times larger, Alt ten times smaller. Values outside the range stay
 * in the field, marked, and are not reported.
 */
export function NumberField({
  value, onChange, meta = {}, nullable = false, hideUnit = false, digits = 6, placeholder, size = "md", invalid, disabled, className, ref,
  min, max, minExclusive, maxExclusive, integer, ...props
}: NumberFieldProps) {
  const range: Range = { min, max, minExclusive, maxExclusive, integer };
  const { unit, scale } = displayUnit(meta);

  // What is being typed, valid only while the outside value is still the one it led to.
  const [draft, setDraft] = useState<{ text: string; value: number | null } | null>(null);
  const [focused, setFocused] = useState(false);
  const stored = value ?? null;
  const typing = draft && Object.is(draft.value, stored) ? draft : null;
  const text = typing?.text ?? numberText(stored, meta, focused ? 12 : digits);

  const read = (input: string): { value: number | null; problem: string | null } => {
    if (!input.trim()) return { value: null, problem: nullable ? null : "Required" };
    const parsed = parseQuantity(input, meta);
    if (parsed === null) return { value: null, problem: unit ? `Not a number in ${unitLabel(unit)} or a known unit` : "Not a number" };
    return { value: parsed, problem: rangeProblem(parsed, range, meta) };
  };
  const problem = typing ? read(typing.text).problem : null;

  const type = (input: string) => {
    const result = read(input);
    if (result.problem) return setDraft({ text: input, value: stored });
    setDraft({ text: input, value: result.value });
    if (!Object.is(result.value, stored)) onChange(result.value);
  };

  const session = useRef<{ start: number | null; step: number }>({ start: stored, step: 1 });
  const begin = () => (session.current = { start: stored, step: stepFor((stored ?? 0) * scale, range, scale) });
  const move = (from: number, steps: number) => {
    const next = nudge(from, steps, session.current.step, range, meta);
    setDraft(null);
    if (!Object.is(next, stored)) onChange(next);
  };

  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === "ArrowUp" || event.key === "ArrowDown") {
      event.preventDefault();
      move(stored ?? 0, (event.key === "ArrowUp" ? 1 : -1) * factor(event));
    } else if (event.key === "Enter") {
      if (!problem) setDraft(null);
      event.currentTarget.select();
    } else if (event.key === "Escape" && typing) {
      event.preventDefault();
      event.stopPropagation();
      setDraft(null);
      if (!Object.is(session.current.start, stored)) onChange(session.current.start);
    }
  };

  const drag = useRef<{ x: number; from: number; active: boolean } | null>(null);
  const onPointerDown = (event: PointerEvent<HTMLInputElement>) => {
    if (focused || disabled || event.button !== 0 || event.pointerType === "touch") return;
    event.preventDefault(); // focus on release, if this turns out to be a click
    event.currentTarget.setPointerCapture(event.pointerId);
    begin();
    drag.current = { x: event.clientX, from: stored ?? 0, active: false };
  };
  const onPointerMove = (event: PointerEvent<HTMLInputElement>) => {
    const d = drag.current;
    if (!d) return;
    const distance = event.clientX - d.x;
    if (!d.active && Math.abs(distance) < SCRUB_THRESHOLD) return;
    d.active = true;
    move(d.from, Math.round(distance / PIXELS_PER_STEP) * factor(event));
  };
  const onPointerUp = (event: PointerEvent<HTMLInputElement>) => {
    const d = drag.current;
    drag.current = null;
    if (!d || d.active) return;
    event.currentTarget.focus();
    event.currentTarget.select();
  };

  return (
    <div className={className}>
      <div className={cx(styles.frame, size === "sm" && styles.sm, (invalid || problem) && styles.invalid, disabled && styles.disabled)}>
        <input
          ref={ref}
          type="text"
          inputMode="decimal"
          autoComplete="off"
          spellCheck={false}
          className={cx(styles.input, styles.mono, styles.number, !focused && !disabled && styles.scrub)}
          value={text}
          placeholder={placeholder}
          disabled={disabled}
          aria-invalid={invalid || problem !== null || undefined}
          data-undoable
          onChange={(event) => type(event.target.value)}
          onFocus={() => {
            begin();
            setFocused(true);
          }}
          onBlur={() => {
            setFocused(false);
            if (!problem) setDraft(null);
          }}
          onKeyDown={onKeyDown}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerCancel={() => (drag.current = null)}
          {...props}
        />
        {!hideUnit && unitLabel(unit) && <span className={styles.unit}>{unitLabel(unit)}</span>}
      </div>
      {problem && (
        <p className={styles.problem} role="alert">
          {problem}
        </p>
      )}
    </div>
  );
}
