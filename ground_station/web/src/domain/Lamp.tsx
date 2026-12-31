import type { ReactNode } from "react";
import { cx } from "@studio/lib/dom";
import { tip, type Tone } from "@studio/ui";
import styles from "./lamp.module.css";

interface LampProps {
  /** What the lamp is about: "Memory card". */
  title: string;
  /** Its state in a word or two: "Ready". */
  word: ReactNode;
  tone: Tone;
  /** What it means or what to do, as a tooltip. */
  hint?: string;
  /** Leads to where something can be done about it. */
  href?: string;
  /** For states that do not come from the board now. */
  still?: boolean;
}

/** A state with its name. The word says the same as the colour. Put several into a `Lamps`. */
export function Lamp({ title, word, tone, hint, href, still = false }: LampProps) {
  const content = (
    <>
      <span className={cx(styles.dot, !still && "live-picture")} />
      <span className={cx("truncate", styles.title)}>{title}</span>
      <span className={cx("truncate", styles.word, !still && "live")}>{word}</span>
    </>
  );
  return href ? (
    <a href={href} className={styles.lamp} data-tone={tone} data-still={still || undefined} {...tip(hint)}>
      {content}
    </a>
  ) : (
    <div className={styles.lamp} data-tone={tone} data-still={still || undefined} {...tip(hint)}>
      {content}
    </div>
  );
}

/** Lamps side by side, as many in a row as there is room for, separated by hairlines. */
export function Lamps({ children }: { children: ReactNode }) {
  return <div className={styles.lamps}>{children}</div>;
}
