import type { MetricsRow } from "../api/types";

/** Columns that describe the row rather than measure something. */
const X_COLUMNS = ["iteration", "wall_time", "env_steps", "step"];

/** The rows of metrics.jsonl by column. Rows need not all have the same keys. */
export class MetricsTable {
  readonly rows: MetricsRow[];
  /** Every numeric column, in order of first appearance. */
  readonly keys: string[];
  private readonly columns = new Map<string, (number | null)[]>();

  constructor(rows: MetricsRow[]) {
    this.rows = rows;
    const keys = new Set<string>();
    for (const row of rows) for (const key in row) if (typeof row[key] === "number") keys.add(key);
    this.keys = [...keys];
  }

  /** Numeric columns worth plotting against an x column. */
  get measures(): string[] {
    return this.keys.filter((k) => !X_COLUMNS.includes(k));
  }

  /** Columns that can serve as the x axis. */
  get axes(): string[] {
    return X_COLUMNS.filter((k) => this.keys.includes(k));
  }

  column(key: string): (number | null)[] {
    let column = this.columns.get(key);
    if (!column) {
      column = this.rows.map((row) => {
        const v = row[key];
        return typeof v === "number" ? v : null;
      });
      this.columns.set(key, column);
    }
    return column;
  }

  /** The rows that have both values, for metrics that are not measured in every iteration. */
  points(axis: string, key: string): { x: number[]; y: number[] } {
    const x: number[] = [];
    const y: number[] = [];
    for (const row of this.rows) {
      const [a, b] = [row[axis], row[key]];
      if (typeof a === "number" && typeof b === "number") {
        x.push(a);
        y.push(b);
      }
    }
    return { x, y };
  }

  last(key: string): number | null {
    for (let i = this.rows.length - 1; i >= 0; i--) {
      const v = this.rows[i]![key];
      if (typeof v === "number") return v;
    }
    return null;
  }
}
