import type { ButtonHTMLAttributes, Ref } from "react";
import { cx } from "../lib/dom";
import styles from "./button.module.css";
import type { Icon } from "./icons";
import { tip } from "./Tooltip";

/** `primary` is the ember button: at most one per page, for the thing the page is for. */
export type ButtonVariant = "default" | "primary" | "quiet" | "danger";

interface Common extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: "md" | "sm";
  ref?: Ref<HTMLButtonElement>;
}

export interface ButtonProps extends Common {
  icon?: Icon;
  /** Shows a spinner and refuses clicks while an action is under way. */
  busy?: boolean;
}

export function Button({ variant = "default", size = "md", icon: IconShape, busy = false, disabled, className, children, ...props }: ButtonProps) {
  return (
    <button
      type="button"
      className={cx(styles.button, styles[variant], size === "sm" && styles.sm, className)}
      disabled={disabled || busy}
      aria-busy={busy || undefined}
      {...props}
    >
      {busy ? <span className={styles.spinner} /> : IconShape && <IconShape size={size === "sm" ? 14 : 16} />}
      {children}
    </button>
  );
}

export interface IconButtonProps extends Omit<Common, "children"> {
  icon: Icon;
  /** Accessible name, also shown as the tooltip. */
  label: string;
  /** Shortcut shown in the tooltip, such as "mod+z". */
  keys?: string;
  /** For buttons that switch something on and off. */
  active?: boolean;
}

export function IconButton({ icon: IconShape, label, keys, active, variant = "quiet", size = "md", className, ...props }: IconButtonProps) {
  return (
    <button
      type="button"
      className={cx(styles.button, styles.iconOnly, styles[variant], size === "sm" && styles.sm, active && styles.active, className)}
      aria-label={label}
      aria-pressed={active}
      {...tip(label, { keys })}
      {...props}
    >
      <IconShape size={size === "sm" ? 14 : 16} />
    </button>
  );
}
