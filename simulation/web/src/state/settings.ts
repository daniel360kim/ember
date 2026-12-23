import { create } from "zustand";
import { persist } from "zustand/middleware";

/** Choices that belong to this browser, kept between visits. */
export interface Settings {
  /** The vehicle every page works on. */
  vehicleId: string | null;
  /** "fast" drops shadows and extra pixels, for machines without a real GPU. */
  graphics: "full" | "fast";
  set: (changes: Partial<Omit<Settings, "set">>) => void;
}

export const useSettings = create<Settings>()(
  persist(
    (set) => ({
      vehicleId: null,
      graphics: "full",
      set: (changes) => set(changes),
    }),
    { name: "ember-studio", partialize: ({ set: _, ...values }) => values },
  ),
);
