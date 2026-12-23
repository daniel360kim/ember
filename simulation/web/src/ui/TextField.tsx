import { useId, type InputHTMLAttributes, type KeyboardEvent, type ReactNode, type Ref, type TextareaHTMLAttributes } from "react";
import { cx } from "../lib/dom";
import styles from "./field.module.css";
import { CloseIcon, SearchIcon, type Icon } from "./icons";

interface TextFieldProps extends Omit<InputHTMLAttributes<HTMLInputElement>, "value" | "onChange" | "size"> {
  value: string;
  onChange: (value: string) => void;
  size?: "md" | "sm";
  mono?: boolean;
  invalid?: boolean;
  icon?: Icon;
  /** Shows a button that empties the field. */
  clearable?: boolean;
  /** The value lives in an undoable document, which then also handles Ctrl-Z. */
  undoable?: boolean;
  ref?: Ref<HTMLInputElement>;
}

export function TextField({ value, onChange, size = "md", mono, invalid, icon: IconShape, clearable, undoable, disabled, className, ...props }: TextFieldProps) {
  return (
    <div className={cx(styles.frame, size === "sm" && styles.sm, invalid && styles.invalid, disabled && styles.disabled, className)}>
      {IconShape && <IconShape size={14} className={styles.adornment} />}
      <input
        type="text"
        spellCheck={false}
        autoComplete="off"
        className={cx(styles.input, mono && styles.mono)}
        value={value}
        disabled={disabled}
        aria-invalid={invalid || undefined}
        data-undoable={undoable || undefined}
        onChange={(event) => onChange(event.target.value)}
        {...props}
      />
      {clearable && value && (
        <button type="button" className={styles.clear} aria-label="Clear" onClick={() => onChange("")}>
          <CloseIcon size={12} />
        </button>
      )}
    </div>
  );
}

/** A TextField for filtering what is on screen. Escape empties it. */
export function SearchField({ onChange, ...props }: Omit<TextFieldProps, "icon" | "clearable">) {
  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key !== "Escape" || !props.value) return;
    event.preventDefault();
    event.stopPropagation();
    onChange("");
  };
  return <TextField icon={SearchIcon} clearable onChange={onChange} onKeyDown={onKeyDown} {...props} />;
}

interface TextAreaProps extends Omit<TextareaHTMLAttributes<HTMLTextAreaElement>, "value" | "onChange"> {
  value: string;
  onChange: (value: string) => void;
  mono?: boolean;
  invalid?: boolean;
  undoable?: boolean;
}

export function TextArea({ value, onChange, mono, invalid, undoable, className, ...props }: TextAreaProps) {
  return (
    <textarea
      spellCheck={false}
      className={cx(styles.area, mono && styles.mono, invalid && styles.invalid, className)}
      value={value}
      aria-invalid={invalid || undefined}
      data-undoable={undoable || undefined}
      onChange={(event) => onChange(event.target.value)}
      {...props}
    />
  );
}

interface FieldProps {
  label: ReactNode;
  help?: ReactNode;
  error?: string | null;
  className?: string;
  /** Receives the id that connects the label. */
  children: (id: string) => ReactNode;
}

/** Label above a control, with help and an error below. SchemaForm has its own rows. */
export function Field({ label, help, error, className, children }: FieldProps) {
  const id = useId();
  return (
    <div className={cx(styles.field, className)}>
      <label className={styles.label} htmlFor={id}>
        {label}
      </label>
      {children(id)}
      {help && <p className={styles.help}>{help}</p>}
      {error && (
        <p className={styles.problem} role="alert">
          {error}
        </p>
      )}
    </div>
  );
}
