import { create } from "zustand";

/** Modal dialogs that are open, the top one last. Nothing outside it can be used, so notices appear inside it. */
export const useModals = create<{ open: readonly HTMLElement[] }>(() => ({ open: [] }));
