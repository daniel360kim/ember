import { Children, type ReactNode } from "react";
import { cx } from "../lib/dom";
import { ErrorIcon, InfoIcon, SuccessIcon, WarningIcon, type Icon } from "./icons";
import styles from "./status.module.css";
import { tip } from "./Tooltip";

/** `ember` is for combustion only; ok, warn and danger always come with a word. */
export type Tone = "neutral" | "accent" | "ember" | "ok" | "warn" | "danger";

interface ReadoutProps {
  label: string;
  /** Already formatted; see lib/format. */
  value: ReactNode;
  unit?: string;
  /** Change against something, e.g. "+3.1 vs saved". */
  delta?: ReactNode;
  status?: Tone;
  size?: "sm" | "md" | "lg";
  /** What the number means. */
  hint?: string;
  /** The value is being recomputed. */
  stale?: boolean;
}

/** A number with its name, as on an instrument. */
export function Readout({ label, value, unit, delta, status, size = "md", hint, stale }: ReadoutProps) {
  return (
    <div className={cx(styles.readout, size !== "md" && styles[size], stale && styles.stale)}>
      <div className={cx("section", styles.readoutLabel)}>
        <span className="truncate" {...tip(hint)}>
          {label}
        </span>
      </div>
      <div className={styles.readoutValue}>
        <span className={styles.readoutMain}>
          {status && <span className={cx(styles.dot, styles[status])} />}
          <span className={cx("num", styles.readoutNumber)}>{value}</span>
          {unit && <span className={styles.readoutUnit}>{unit}</span>}
        </span>
        {delta && <span className={cx("num", styles.readoutDelta)}>{delta}</span>}
      </div>
    </div>
  );
}

/** Readouts side by side, separated by hairlines. */
export function ReadoutRow({ className, children }: { className?: string; children: ReactNode }) {
  return <div className={cx(styles.row, className)}>{Children.toArray(children)}</div>;
}

interface StatusDotProps {
  tone: Tone;
  /** Something is going on right now. */
  pulse?: boolean;
  children?: ReactNode;
}

/** A status lamp with its meaning in words next to it. */
export function StatusDot({ tone, pulse, children }: StatusDotProps) {
  const dot = <span className={cx(styles.dot, styles[tone], pulse && styles.pulse)} />;
  return children ? (
    <span className={styles.status}>
      {dot}
      {children}
    </span>
  ) : (
    dot
  );
}

export function Badge({ tone = "neutral", children }: { tone?: Tone; children: ReactNode }) {
  return <span className={cx(styles.badge, styles[tone])}>{children}</span>;
}

interface ProgressProps {
  /** 0 to 1, or null when it cannot be known. */
  value: number | null;
  label: string;
  tone?: Tone;
}

export function Progress({ value, label, tone = "accent" }: ProgressProps) {
  const percent = value === null ? undefined : Math.round(Math.min(Math.max(value, 0), 1) * 100);
  return (
    <span
      className={cx(styles.progress, styles[tone], percent === undefined && styles.indeterminate)}
      role="progressbar"
      aria-label={label}
      aria-valuenow={percent}
      aria-valuemin={0}
      aria-valuemax={100}
    >
      <span className={styles.bar} style={percent === undefined ? undefined : { width: `${percent}%` }} />
    </span>
  );
}

const NOTICE_ICONS: Partial<Record<Tone, Icon>> = { ok: SuccessIcon, warn: WarningIcon, danger: ErrorIcon };

/** A message that belongs to a place on the page and stays there. */
export function Notice({ tone = "neutral", actions, children }: { tone?: Tone; actions?: ReactNode; children: ReactNode }) {
  const IconShape = NOTICE_ICONS[tone] ?? InfoIcon;
  return (
    <div className={cx(styles.notice, styles[tone])} role={tone === "danger" ? "alert" : undefined}>
      <IconShape size={14} />
      <div className={styles.noticeText}>{children}</div>
      {actions}
    </div>
  );
}

interface EmptyStateProps {
  icon?: Icon;
  title: string;
  /** What to do next, or why there is nothing. */
  children?: ReactNode;
  actions?: ReactNode;
}

export function EmptyState({ icon: IconShape, title, children, actions }: EmptyStateProps) {
  return (
    <div className={styles.empty}>
      {IconShape && <IconShape size={28} strokeWidth={0.9} className={styles.emptyIcon} />}
      <p className={styles.emptyTitle}>{title}</p>
      {children && <div className={styles.emptyMessage}>{children}</div>}
      {actions && <div className={styles.emptyActions}>{actions}</div>}
    </div>
  );
}
