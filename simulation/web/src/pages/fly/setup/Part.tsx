import type { ReactNode } from "react";
import type { FieldError } from "../../../api/types";
import { plural } from "../../../lib/format";
import { Section } from "../../../ui";
import styles from "../fly.module.css";
import { usePage } from "../page";

interface PartProps {
  id: string;
  title: string;
  /** What is set in it, to be read while it is closed. */
  summary: string;
  errors?: readonly FieldError[];
  defaultOpen?: boolean;
  children: ReactNode;
}

/** A part of the setup. It remembers whether it is open, and opens by itself for a mistake. */
export function Part({ id, title, summary, errors = [], defaultOpen = true, children }: PartProps) {
  const chosen = usePage((s) => s.open[id]);
  const open = chosen ?? (defaultOpen || errors.length > 0);
  const meta = errors.length > 0 ? <span className={styles.wrong}>{plural(errors.length, "problem")}</span> : open ? undefined : summary;
  return (
    <Section title={title} meta={meta} open={open} onToggle={(next) => usePage.setState((s) => ({ open: { ...s.open, [id]: next } }))} className={styles.part}>
      {children}
    </Section>
  );
}
