import { firstAt } from "../live/table";

type Values = ArrayLike<number>;

export interface Thinned {
  t: Values;
  columns: Values[];
}

/** Widths of the slots that rows are gathered in, s: powers of two, so that a chart that moves on keeps the same slots. */
const slotFor = (span: number, slots: number): number => 2 ** Math.ceil(Math.log2(span / slots));

const part = (values: Values, from: number, to: number): Values =>
  values instanceof Float32Array || values instanceof Float64Array ? values.subarray(from, to) : Array.prototype.slice.call(values, from, to);

/**
 * The rows between two times, as few as show the same picture on `pixels` pixels: from every slot those in which one of
 * the columns is smallest or largest, and one gap if there is one. The slots lie at fixed times, so that nothing
 * flickers while new rows arrive. One row more on either side lets the lines reach the edges.
 */
export function thin(t: Values, columns: readonly Values[], from: number, to: number, pixels: number): Thinned {
  const start = Math.max(0, firstAt(t, from) - 1);
  const end = Math.min(t.length, firstAt(t, to) + 1);
  const slots = Math.max(1, Math.floor(pixels));
  if (end - start <= 2 * slots) return { t: part(t, start, end), columns: columns.map((c) => part(c, start, end)) };

  const width = slotFor(Math.max(to - from, 1e-9), slots);
  const kept: number[] = [];
  const least = new Int32Array(columns.length);
  const most = new Int32Array(columns.length);
  const flush = (gap: number, last: number) => {
    const rows = new Set<number>();
    for (let c = 0; c < columns.length; c++) {
      if (least[c]! >= 0) rows.add(least[c]!).add(most[c]!);
    }
    if (gap >= 0) rows.add(gap);
    if (last === end - 1) rows.add(last); // the newest value is the one that is read off
    kept.push(...[...rows].sort((a, b) => a - b));
  };
  let i = start;
  while (i < end) {
    const next = (Math.floor(t[i]! / width) + 1) * width;
    let gap = -1;
    least.fill(-1);
    most.fill(-1);
    let j = i;
    for (; j < end && t[j]! < next; j++) {
      for (let c = 0; c < columns.length; c++) {
        const values = columns[c]!;
        const v = values[j]!;
        if (v !== v) gap = j;
        else {
          if (least[c]! < 0 || v < values[least[c]!]!) least[c] = j;
          if (most[c]! < 0 || v > values[most[c]!]!) most[c] = j;
        }
      }
    }
    if (j === i) j++; // a time that is not a number
    flush(gap, j - 1);
    i = j;
  }
  return { t: Float64Array.from(kept, (k) => t[k]!), columns: columns.map((c) => Float32Array.from(kept, (k) => c[k]!)) };
}
