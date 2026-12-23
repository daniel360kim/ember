import { SERIES } from "../lib/theme";

/**
 * Runs picked for comparison, by colour slot. A slot that becomes free stays empty until the
 * next run takes it, so the remaining runs keep their colours.
 */
export type Slots = readonly string[];

export const MOST_COMPARED = SERIES.length;

export const parseSlots = (text: string): Slots => (text ? text.split(",") : []);
export const formatSlots = (slots: Slots): string => slots.join(",");

/** Slots after the selection became `ids`; null when there are too many. */
export function assignSlots(slots: Slots, ids: ReadonlySet<string>): Slots | null {
  if (ids.size > MOST_COMPARED) return null;
  const next = slots.map((id) => (ids.has(id) ? id : ""));
  for (const id of ids) {
    if (next.includes(id)) continue;
    const free = next.indexOf("");
    if (free >= 0) next[free] = id;
    else next.push(id);
  }
  while (next.at(-1) === "") next.pop();
  return next;
}

/** Colour of every picked run. Pages that use the first colours for something else pass the others. */
export const slotColors = (slots: Slots, colors: readonly string[] = SERIES): Map<string, string> => new Map(slots.flatMap((id, i) => (id && colors[i] ? [[id, colors[i]]] : [])));
