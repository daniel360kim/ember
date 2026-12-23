import { useState, type ReactNode } from "react";
import { cx } from "../lib/dom";
import { ChevronRightIcon, tip } from "../ui";
import styles from "./form.module.css";

interface BlockHeaderProps {
  title: string;
  meta?: string;
  help?: string;
  /** Number of errors inside, shown even while it is closed. */
  errors?: number;
  open: boolean;
  onToggle: () => void;
  actions?: ReactNode;
  quiet?: boolean;
}

export function BlockHeader({ title, meta, help, errors = 0, open, onToggle, actions, quiet }: BlockHeaderProps) {
  return (
    <div className={styles.blockHeader}>
      <button type="button" className={styles.blockToggle} aria-expanded={open} onClick={onToggle} {...tip(help)}>
        <ChevronRightIcon size={13} className={styles.chevron} />
        <span className={cx("truncate", styles.blockTitle, quiet && "dim")}>{title}</span>{" "}
        {meta && <span className={cx("truncate", styles.blockMeta)}>{meta}</span>}
      </button>
      {errors > 0 && <span className={styles.count}>{errors}</span>}
      {actions && <div className={styles.actions}>{actions}</div>}
    </div>
  );
}

export function Messages({ messages }: { messages: readonly string[] }) {
  return messages.map((message) => (
    <p key={message} className={styles.error} role="alert">
      {message}
    </p>
  ));
}

interface BlockProps extends Omit<BlockHeaderProps, "open" | "onToggle"> {
  messages?: readonly string[];
  defaultOpen?: boolean;
  children: ReactNode;
}

/** A collapsible part of a form. Until somebody closes it, it opens by itself when there is an error inside. */
export function Block({ messages = [], defaultOpen = true, children, ...header }: BlockProps) {
  const [chosen, setChosen] = useState<boolean | null>(null);
  const open = chosen ?? (defaultOpen || (header.errors ?? 0) > 0);
  return (
    <div className={styles.block}>
      <BlockHeader {...header} open={open} onToggle={() => setChosen(!open)} />
      <Messages messages={messages} />
      {open && <div className={styles.nested}>{children}</div>}
    </div>
  );
}
