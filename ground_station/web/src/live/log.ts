import { Pulse } from "./pulse";

/** The last rows of a list that only grows, numbered by `n`. */
export class Log<Row extends { n: number }> {
  readonly pulse = new Pulse();
  /** A new array with every change, oldest first. */
  rows: readonly Row[] = [];
  private readonly most: number;

  constructor(most: number) {
    this.most = most;
  }

  /** After a reconnection the server may send rows again, or, if it was restarted, count from the beginning: what arrives replaces what has the same or a later number. */
  append(rows: readonly Row[]): void {
    if (rows.length === 0) return;
    const from = rows[0]!.n;
    let keep = this.rows.length;
    while (keep > 0 && this.rows[keep - 1]!.n >= from) keep--;
    this.rows = [...this.rows.slice(0, keep), ...rows].slice(-this.most);
    this.pulse.changed();
  }

  clear(): void {
    if (this.rows.length === 0) return;
    this.rows = [];
    this.pulse.changed();
  }
}
