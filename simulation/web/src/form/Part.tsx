import type { ReactNode } from "react";
import type { FieldError } from "../api/types";
import { plural } from "../lib/format";
import { Section } from "../ui";
import styles from "./form.module.css";

interface PartProps {
  title: string;
  /** What is set in it, to be read while it is closed. */
  summary: string;
  errors?: readonly FieldError[];
  /** Whether somebody has opened or closed it; otherwise it is as `defaultOpen` says, and opens by itself for a mistake. */
  open: boolean | undefined;
  onToggle: (open: boolean) => void;
  defaultOpen?: boolean;
  children: ReactNode;
}

/** A part of the settings of a run, with a heading of its own. */
export function Part({ title, summary, errors = [], open: chosen, onToggle, defaultOpen = true, children }: PartProps) {
  const open = chosen ?? (defaultOpen || errors.length > 0);
  const meta = errors.length > 0 ? <span className={styles.wrong}>{plural(errors.length, "problem")}</span> : open ? undefined : summary;
  return (
    <Section title={title} meta={meta} open={open} onToggle={onToggle} className={styles.part}>
      {children}
    </Section>
  );
}
