import { useEffect, useRef, type ReactNode } from "react";
import { cx } from "../lib/dom";
import styles from "./choice.module.css";

interface ToggleProps {
  checked: boolean;
  onChange: (checked: boolean) => void;
  /** Accessible name; also visible unless `children` replaces it. */
  label: string;
  children?: ReactNode;
  hideLabel?: boolean;
  disabled?: boolean;
  className?: string;
}

/** A switch: takes effect at once. */
export function Toggle({ checked, onChange, label, children, hideLabel, disabled, className }: ToggleProps) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      disabled={disabled}
      className={cx(styles.toggle, className)}
      onClick={() => onChange(!checked)}
    >
      <span className={styles.track}>
        <span className={styles.thumb} />
      </span>
      {!hideLabel && (children ?? label)}
    </button>
  );
}

interface CheckboxProps {
  checked: boolean;
  onChange: (checked: boolean) => void;
  label: string;
  /** Some but not all of the things it stands for. */
  indeterminate?: boolean;
  hideLabel?: boolean;
  disabled?: boolean;
}

/** One item of a set, as in a selectable table. */
export function Checkbox({ checked, onChange, label, indeterminate = false, hideLabel, disabled }: CheckboxProps) {
  const ref = useRef<HTMLInputElement>(null);
  useEffect(() => {
    ref.current!.indeterminate = indeterminate;
  }, [indeterminate]);
  const box = (
    <input
      ref={ref}
      type="checkbox"
      className={styles.checkbox}
      checked={checked}
      disabled={disabled}
      aria-label={hideLabel ? label : undefined}
      onChange={(event) => onChange(event.target.checked)}
    />
  );
  return hideLabel ? (
    box
  ) : (
    <label className={styles.checkLabel}>
      {box}
      {label}
    </label>
  );
}
