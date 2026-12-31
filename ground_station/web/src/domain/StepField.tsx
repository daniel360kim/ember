import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState, type FocusEvent, type KeyboardEvent, type PointerEvent as ReactPointerEvent } from "react";
import { cx, useLatest } from "@studio/lib/dom";
import { clean, unitLabel, type UnitMeta } from "@studio/lib/units";
import { NumberField, tip } from "@studio/ui";
import { NO_VALUE } from "./format";
import { decimalsOf, decimalsShown, readTyped, stepped, withUnit, type Limits } from "./steps";
import styles from "./stepfield.module.css";

export interface NamedPosition {
  label: string;
  value: number;
}

interface StepFieldProps extends Limits {
  /** Name of the control. */
  label: string;
  hideLabel?: boolean;
  /** What is asked for now. Null while it is not known: then only typing and named positions work. */
  value: number | null;
  /** Called with every step, and with a typed value once Enter is pressed. */
  onChange: (value: number) => void;
  /** Coarse, middle and fine; or two, when there is nothing finer or no room. The arrow keys take the middle one, or the smaller of two. */
  steps?: readonly [number, number, number] | readonly [number, number];
  /** Only the number, where there is little room: the arrow keys still make steps, and why it is disabled is a tooltip. */
  bare?: boolean;
  unit?: UnitMeta;
  /** Buttons for values that have a name: "Center", "Released". */
  positions?: readonly NamedPosition[];
  /** Shows a thin scale with the limits, the value and the named positions. */
  scale?: boolean;
  /** Second mark on the scale and a number below it: what the board reports. */
  actual?: number | null;
  actualLabel?: string;
  /** Why it cannot be changed now. */
  disabled?: string | null;
  /** Said in the line below while the field itself has nothing to say: that the board refused, or that there is no battery. */
  remark?: { text: string; tone?: "warn" | "danger" } | null;
  size?: "md" | "lg";
  className?: string;
}

const DEGREES: UnitMeta = { unit: "deg" };
/** A held button repeats after this time, and then with this pause, ms. */
const HOLD = 400;
const REPEAT = 110;
/** For this long after a step the value shown is the one asked for, even if the outside has not followed yet, ms. */
const AHEAD = 1200;
const MESSAGE = 4000;

/**
 * An exact value: type it and press Enter, or go in steps with the buttons or the arrow keys (Shift for the coarse
 * step, Alt for the fine one). Nothing happens while somebody is still typing, and nothing goes past a limit without
 * saying so.
 */
export function StepField({
  label, hideLabel, value, onChange, min, max, integer, steps = [5, 1, 0.1], bare = false, unit = DEGREES, positions, scale = false, actual, actualLabel = "Now", disabled = null, remark = null,
  size = "md", className,
}: StepFieldProps) {
  const id = useId();
  const field = useRef<HTMLDivElement>(null);
  /** What is being typed and not confirmed yet, and the last usable value on the way, which NumberField wants to have. */
  const [typed, setTyped] = useState<{ text: string; value: number | null } | null>(null);
  const [round, setRound] = useState(0);
  const [focused, setFocused] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [ahead, setAhead] = useState<number | null>(null);
  const [coarse, middle, fine = middle] = steps;
  const limits: Limits = { min, max, integer };
  const decimals = decimalsOf(fine);
  const locked = disabled !== null;
  const wanted = ahead ?? value;

  // The outside has followed, or it will not.
  useEffect(() => {
    if (ahead === null) return;
    if (ahead === value) return setAhead(null);
    const timer = setTimeout(() => setAhead(null), AHEAD);
    return () => clearTimeout(timer);
  }, [ahead, value]);
  useEffect(() => {
    if (!message) return;
    const timer = setTimeout(() => setMessage(null), MESSAGE);
    return () => clearTimeout(timer);
  }, [message]);

  // What is typed next replaces the number, also after steps with the arrow keys and after Escape.
  useLayoutEffect(() => {
    if (focused && !typed) field.current!.querySelector("input")!.select();
  }, [focused, typed, wanted]);

  // Steps can come faster than React renders, so each starts from the last value that was asked for.
  const last = useLatest(wanted);
  const go = (next: number) => {
    setTyped(null);
    last.current = next;
    setAhead(next);
    onChange(next);
  };
  const step = (by: number) => {
    if (locked || last.current === null) return;
    const move = stepped(last.current, by, limits, unit);
    setMessage(move.message);
    if (move.value !== last.current) go(move.value);
  };

  const reading = typed && readTyped(typed.text, limits, unit);
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === "ArrowUp" || event.key === "ArrowDown") {
      // NumberField has steps of its own, which are not these.
      event.stopPropagation();
      event.preventDefault();
      step((event.key === "ArrowUp" ? 1 : -1) * (event.shiftKey ? coarse : event.altKey ? fine : middle));
    } else if (event.key === "Enter") {
      event.preventDefault();
      if (reading?.problem === null) go(reading.value);
    } else if (event.key === "Escape") {
      setTyped(null);
    }
  };
  const onPointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (focused || locked || event.button !== 0) return;
    // NumberField changes its value when it is dragged sideways: too easy to do by accident with something that moves.
    event.stopPropagation();
    event.preventDefault();
    const input = field.current!.querySelector("input")!;
    input.focus();
    input.select();
  };
  const onType = (text: string) => {
    setMessage(null);
    setTyped({ text, value: readTyped(text, limits, unit).value ?? (typed ? typed.value : wanted) });
  };

  const note = (bare ? null : disabled) ?? (reading ? (reading.problem ?? "Press Enter to use it") : (message ?? remark?.text));
  const tone = disabled !== null ? undefined : reading ? (reading.problem ? "warn" : undefined) : message ? "warn" : remark?.tone;
  const buttons = (sign: 1 | -1) => {
    const own = [...steps];
    return (
      <div className={styles.steps}>
        {(sign < 0 ? own : own.toReversed()).map((by) => (
          <StepButton key={by} by={sign * by} disabled={locked || wanted === null} label={`${label}: ${sign < 0 ? "minus" : "plus"} ${withUnit(by, unit)}`} onStep={step} />
        ))}
      </div>
    );
  };
  return (
    <div className={cx(styles.stepField, bare && styles.bare, size === "lg" && styles.lg, className)} role="group" aria-label={label} {...tip((bare && disabled) || undefined)}>
      {(!hideLabel || actual !== undefined) && (
        <div className={styles.head}>
          {!hideLabel && (
            <label htmlFor={id} className={styles.label}>
              {label}
            </label>
          )}
          {actual !== undefined && (
            <span className={styles.actual}>
              {actualLabel} <span className="num live">{actual === null ? NO_VALUE : `${actual.toFixed(decimals)}${unitLabel(unit.unit ?? "")}`}</span>
            </span>
          )}
        </div>
      )}
      <div className={styles.controls}>
        {!bare && buttons(-1)}
        <div
          ref={field}
          className={cx(styles.field, typed && styles.typing)}
          onKeyDownCapture={onKeyDown}
          onPointerDownCapture={onPointerDown}
          // Not while capturing: React would render, and put the old text back, before NumberField hears of the new one.
          onInput={(event) => onType((event.target as HTMLInputElement).value)}
          onFocus={(event: FocusEvent<HTMLDivElement>) => {
            setFocused(true);
            (event.target as HTMLElement as HTMLInputElement).select();
          }}
          onBlur={() => {
            setFocused(false);
            // What was not confirmed does not count, and is not left lying in the field either.
            if (typed) setRound(round + 1);
            setTyped(null);
          }}
        >
          <NumberField
            key={round} id={id} value={typed ? typed.value : wanted} onChange={() => {}} meta={unit} min={min} max={max} hideUnit disabled={locked}
            aria-label={label} aria-describedby={`${id}-note`}
          />
          {!focused && (
            <span className={cx("num", styles.shown)} aria-hidden>
              {wanted === null ? NO_VALUE : wanted.toFixed(decimalsShown(wanted, decimals))}
              <small>{unitLabel(unit.unit ?? "")}</small>
            </span>
          )}
        </div>
        {!bare && buttons(1)}
      </div>
      {scale && <Scale value={wanted} actual={actual} positions={positions ?? []} min={min} max={max} unit={unit} disabled={locked} onPick={(v) => (setMessage(null), go(Math.min(Math.max(clean(Math.round(v / middle) * middle), min), max)))} />}
      <div className={cx(styles.foot, positions !== undefined && styles.named)}>
        {positions && positions.length > 0 && (
          <div className={styles.positions}>
            {positions.map((p) => (
              <button key={p.label} type="button" className={styles.position} disabled={locked} aria-pressed={wanted === p.value} onClick={() => (setMessage(null), go(p.value))}>
                {p.label}
                <span className="num">{withUnit(p.value, unit)}</span>
              </button>
            ))}
          </div>
        )}
        <p id={`${id}-note`} className={styles.note} data-tone={tone} role="status">
          {note}
        </p>
      </div>
    </div>
  );
}

function StepButton({ by, label, disabled, onStep }: { by: number; label: string; disabled: boolean; onStep: (by: number) => void }) {
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const step = useLatest(() => onStep(by));
  const stop = useCallback(() => clearTimeout(timer.current), []);
  useEffect(() => stop, [stop]);
  useEffect(() => {
    if (disabled) stop();
  }, [disabled, stop]);
  const again = () => {
    step.current();
    timer.current = setTimeout(again, REPEAT);
  };
  return (
    <button
      type="button"
      className={cx("num", styles.step)}
      aria-label={label}
      // The arrow keys do the same in the field. Six stops on the way to the next control would be in the way.
      tabIndex={-1}
      disabled={disabled}
      onPointerDown={(event) => {
        if (event.button !== 0) return;
        event.currentTarget.setPointerCapture(event.pointerId);
        step.current();
        timer.current = setTimeout(again, HOLD);
      }}
      onPointerUp={stop}
      onPointerCancel={stop}
      onLostPointerCapture={stop}
      onBlur={stop}
      // The keyboard, and whatever presses buttons without a pointer.
      onClick={(event) => event.detail === 0 && step.current()}
    >
      {by < 0 ? "−" : "+"}
      {Math.abs(by)}
    </button>
  );
}

interface ScaleProps extends Limits {
  value: number | null;
  actual: number | null | undefined;
  positions: readonly NamedPosition[];
  unit: UnitMeta;
  disabled: boolean;
  onPick: (value: number) => void;
}

/** Where the value lies between its limits. A click goes there roughly; the field is for exact values. */
function Scale({ value, actual, positions, min, max, unit, disabled, onPick }: ScaleProps) {
  const at = (v: number) => `${(100 * (Math.min(Math.max(v, min), max) - min)) / (max - min)}%`;
  return (
    <div
      className={styles.scale}
      aria-hidden
      data-disabled={disabled || undefined}
      onClick={(event) => {
        const box = event.currentTarget.getBoundingClientRect();
        if (!disabled) onPick(Math.min(Math.max(min + ((event.clientX - box.left) / box.width) * (max - min), min), max));
      }}
    >
      <span className={styles.track} />
      {positions.map((p) => (
        <span key={p.label} className={styles.tick} style={{ left: at(p.value) }} />
      ))}
      {actual !== null && actual !== undefined && <span className={cx(styles.now, "live-picture")} style={{ left: at(actual) }} />}
      {value !== null && <span className={styles.mark} style={{ left: at(value) }} />}
      <span className={cx("num", styles.least)}>{withUnit(min, unit)}</span>
      <span className={cx("num", styles.most)}>{withUnit(max, unit)}</span>
    </div>
  );
}
