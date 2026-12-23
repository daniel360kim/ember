import { useId, type KeyboardEvent, type ReactNode } from "react";
import { cx } from "../lib/dom";
import styles from "./choice.module.css";

export interface Tab<T extends string> {
  id: T;
  label: string;
  /** Number of things behind the tab. */
  count?: number;
  disabled?: boolean;
}

interface TabsProps<T extends string> {
  tabs: readonly Tab<T>[];
  active: T;
  onChange: (id: T) => void;
  label: string;
  className?: string;
}

/** The tab strip only; render the active content below it, inside a TabPanel. */
export function Tabs<T extends string>({ tabs, active, onChange, label, className }: TabsProps<T>) {
  const id = useId();
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (!step) return;
    event.preventDefault();
    const open = tabs.filter((t) => !t.disabled);
    const next = open[(open.findIndex((t) => t.id === active) + step + open.length) % open.length]!;
    onChange(next.id);
    (event.currentTarget.children[tabs.indexOf(next)] as HTMLElement).focus();
  };
  return (
    <div role="tablist" aria-label={label} className={cx(styles.tabs, className)} onKeyDown={onKeyDown}>
      {tabs.map((tab) => (
        <button
          key={tab.id}
          id={`${id}-${tab.id}`}
          type="button"
          role="tab"
          aria-selected={tab.id === active}
          tabIndex={tab.id === active ? 0 : -1}
          disabled={tab.disabled}
          className={styles.tab}
          onClick={() => onChange(tab.id)}
        >
          {tab.label}
          {tab.count !== undefined && <span className={styles.count}>{tab.count}</span>}
        </button>
      ))}
    </div>
  );
}

export function TabPanel({ label, className, children }: { label: string; className?: string; children: ReactNode }) {
  return (
    <div role="tabpanel" aria-label={label} className={className}>
      {children}
    </div>
  );
}
