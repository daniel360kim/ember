import { Pulse } from "./pulse";

type Column = Float32Array<ArrayBuffer> | Float64Array<ArrayBuffer>;

/** A time history: columns of the same length, with the time in `t`. Both the live tables and recorded flights are one. */
export interface Columns {
  readonly length: number;
  /** Null when there is no such column. The view is valid until more rows arrive. */
  column(name: string): ArrayLike<number> | null;
}

const FIRST_ROWS = 4096;
/** Almost six hours at 50 rows a second, about 90 MB. */
const MOST_ROWS = 2 ** 20;

/**
 * Rows that keep coming, stored by column. The time never goes backwards: a gap, which arrives as a row of NaN, takes
 * the time of the row before it.
 */
export class Table<Name extends string = string> implements Columns {
  readonly names: readonly Name[];
  readonly pulse = new Pulse();
  length = 0;
  /** Counts the changes. */
  version = 0;
  /** Index of the newest row that is not a gap, or -1. */
  newest = -1;
  private readonly most: number;
  private data: Record<string, Column> = {};
  private capacity = 0;
  private views: { version: number; columns: Record<string, Column> } = { version: -1, columns: {} };
  private read: { version: number; row: Record<Name, number> | null } = { version: -1, row: null };

  constructor(names: readonly Name[], most = MOST_ROWS) {
    this.names = names;
    this.most = most;
    this.reserve(Math.min(FIRST_ROWS, most));
  }

  /** Adds rows. A column that is missing is filled with NaN. Rows that are here already, as after a reconnection, are left out. */
  append(arrays: Record<string, Column | undefined>): void {
    const last = this.length ? this.data.t![this.length - 1]! : -Infinity;
    // From the end, because a gap among the rows that are known has no time of its own to compare.
    let known = arrays.t?.length ?? 0;
    while (known > 0 && !(arrays.t![known - 1]! <= last)) known--;
    const count = (arrays.t?.length ?? 0) - known;
    if (count <= 0) return;
    if (this.length + count > this.most) this.forget(Math.max(Math.ceil(this.most / 4), this.length + count - this.most));
    if (this.length + count > this.capacity) this.reserve(Math.min(Math.max(2 * this.capacity, this.length + count), Math.max(this.most, count)));
    const start = this.length;
    for (const name of this.names) {
      const values = arrays[name];
      if (values) this.data[name]!.set(values.subarray(known), start);
      else this.data[name]!.fill(NaN, start, start + count);
    }
    this.length = start + count;
    const t = this.data.t!;
    for (let i = start; i < this.length; i++) if (!(t[i]! >= (t[i - 1] ?? -Infinity))) t[i] = t[i - 1] ?? 0;
    for (let i = this.length - 1; i >= start; i--) {
      if (this.names.every((name) => name === "t" || Number.isNaN(this.data[name]![i]))) continue;
      this.newest = i;
      break;
    }
    this.touch();
  }

  clear(): void {
    this.length = 0;
    this.newest = -1;
    this.touch();
  }

  column(name: string): Column | null {
    if (this.views.version !== this.version) this.views = { version: this.version, columns: {} };
    const whole = this.data[name];
    return whole ? (this.views.columns[name] ??= whole.subarray(0, this.length) as Column) : null;
  }

  /** The newest row that is not a gap. The same object until something changes. */
  get row(): Record<Name, number> | null {
    if (this.read.version !== this.version) {
      const at = this.newest;
      const row = at < 0 ? null : (Object.fromEntries(this.names.map((name) => [name, this.data[name]![at]!])) as Record<Name, number>);
      this.read = { version: this.version, row };
    }
    return this.read.row;
  }

  private touch(): void {
    this.version++;
    this.pulse.changed();
  }

  private reserve(rows: number): void {
    for (const name of this.names) {
      const larger: Column = name === "t" ? new Float64Array(rows) : new Float32Array(rows);
      const old = this.data[name];
      if (old) larger.set(old.subarray(0, this.length));
      this.data[name] = larger;
    }
    this.capacity = rows;
  }

  /** Drops the oldest rows. */
  private forget(rows: number): void {
    const count = Math.min(rows, this.length);
    for (const name of this.names) this.data[name]!.copyWithin(0, count, this.length);
    this.length -= count;
    this.newest = Math.max(-1, this.newest - count);
  }
}

/** Index of the first row at or after a time. */
export function firstAt(t: ArrayLike<number>, time: number): number {
  let low = 0;
  let high = t.length;
  while (low < high) {
    const mid = (low + high) >> 1;
    if (t[mid]! < time) low = mid + 1;
    else high = mid;
  }
  return low;
}
