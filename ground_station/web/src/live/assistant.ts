import { create } from "zustand";
import type { AssistantEvent, AssistantView } from "../api/types";

/** The conversation after something happened in it. */
export function applyAssistant(view: AssistantView, event: AssistantEvent): AssistantView {
  if (event.type === "view") return event.view;
  const last = view.items.at(-1);
  if (last && last.kind === event.kind) return { ...view, items: [...view.items.slice(0, -1), { ...last, text: last.text + event.text }] };
  return { ...view, items: [...view.items, { kind: event.kind, text: event.text }] };
}

interface AssistantStore extends AssistantView {
  apply: (event: AssistantEvent) => void;
}

/** The conversation with the assistant, kept up to date by the live feed: `useAssistantView((s) => s.items)`. */
export const useAssistantView = create<AssistantStore>((set) => ({
  items: [],
  busy: false,
  question: null,
  apply: (event) => set((s) => applyAssistant({ items: s.items, busy: s.busy, question: s.question }, event)),
}));
