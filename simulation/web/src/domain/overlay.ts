import { useMemo } from "react";
import { useQueryParam } from "../app/router";
import { SERIES } from "../lib/theme";
import { toast } from "../ui/Toasts";
import { assignSlots, formatSlots, MOST_COMPARED, parseSlots, slotColors, type Slots } from "./slots";

/** What is laid over the run on screen. That one has the first colour, and every other one keeps its own while more come and go. */

export const MAIN_COLOR = SERIES[0];
export const OTHER_COLORS = SERIES.slice(1);
export const MOST_OTHERS = MOST_COMPARED - 1;

export const otherColors = (slots: Slots): Map<string, string> => slotColors(slots, OTHER_COLORS);

/** Which ones, as the address keeps them, and how to change that. */
export function useOverlay(): { slots: Slots; lay: (id: string, on: boolean) => void } {
  const [picked, pick] = useQueryParam<string>("with", "");
  const slots = useMemo(() => parseSlots(picked), [picked]);
  const lay = (id: string, on: boolean) => {
    const ids = new Set(slots.filter(Boolean));
    if (on) ids.add(id);
    else ids.delete(id);
    const next = ids.size <= MOST_OTHERS ? assignSlots(slots, ids) : null;
    if (next) pick(formatSlots(next));
    else toast.info(`Up to ${MOST_OTHERS} can be laid over the one on screen`);
  };
  return { slots, lay };
}
