import type { ReactNode } from "react";
import styles from "./gallery.module.css";

export function Block({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className={styles.block}>
      <h2 className="section">{title}</h2>
      {children}
    </section>
  );
}
