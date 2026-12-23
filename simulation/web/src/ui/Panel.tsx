import { useState, type ReactNode } from "react";
import { cx } from "../lib/dom";
import { ChevronRightIcon } from "./icons";
import styles from "./layout.module.css";

interface PanelProps {
  title?: ReactNode;
  /** Quiet text after the title: a count, a unit, a date. */
  meta?: ReactNode;
  actions?: ReactNode;
  /** Body without padding, for charts, tables and 3D views. */
  flush?: boolean;
  className?: string;
  children: ReactNode;
}

/**
 * A titled area. It has no border: put panels in a `.panes` grid or a SplitPane, where
 * neighbours share a hairline.
 */
export function Panel({ title, meta, actions, flush, className, children }: PanelProps) {
  return (
    <section className={cx(styles.panel, className)}>
      {(title || actions) && (
        <header className={styles.panelHeader}>
          <h2 className={cx("section truncate", styles.panelTitle)}>{title}</h2>
          {meta && <span className={styles.panelMeta}>{meta}</span>}
          {actions && <div className={styles.panelActions}>{actions}</div>}
        </header>
      )}
      <div className={cx(styles.panelBody, flush && styles.flush)}>{children}</div>
    </section>
  );
}

interface SectionProps {
  title: ReactNode;
  meta?: ReactNode;
  actions?: ReactNode;
  defaultOpen?: boolean;
  /** Controlled state, together with onToggle. */
  open?: boolean;
  onToggle?: (open: boolean) => void;
  className?: string;
  children: ReactNode;
}

/** A collapsible group inside a panel. */
export function Section({ title, meta, actions, defaultOpen = true, open: controlled, onToggle, className, children }: SectionProps) {
  const [own, setOwn] = useState(defaultOpen);
  const open = controlled ?? own;
  return (
    <section className={cx(styles.section, className)}>
      <header className={styles.sectionHeader}>
        <button
          type="button"
          className={styles.sectionToggle}
          aria-expanded={open}
          onClick={() => {
            setOwn(!open);
            onToggle?.(!open);
          }}
        >
          <ChevronRightIcon size={13} className={styles.chevron} />
          <span className="section truncate">{title}</span>{" "}
          {meta && <span className={cx("truncate", styles.sectionMeta)}>{meta}</span>}
        </button>
        {actions}
      </header>
      {open && <div className={styles.sectionBody}>{children}</div>}
    </section>
  );
}

interface PageProps {
  title: ReactNode;
  /** One line about what is shown. */
  detail?: ReactNode;
  /** Page-wide actions; the primary one last. */
  actions?: ReactNode;
  children: ReactNode;
}

/** Frame of a page: header with title and actions, body that fills the rest. */
export function Page({ title, detail, actions, children }: PageProps) {
  return (
    <div className={styles.page}>
      <header className={styles.pageHeader}>
        <h1 className={styles.pageTitle}>{title}</h1>
        {detail && <div className={cx("truncate", styles.pageDetail)}>{detail}</div>}
        {actions && <div className={styles.pageActions}>{actions}</div>}
      </header>
      <div className={styles.pageBody}>{children}</div>
    </div>
  );
}
