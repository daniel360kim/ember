import { create } from "zustand";
import { persist } from "zustand/middleware";

/** Choices that belong to this browser, kept between visits. */
interface Settings {
  /** Says aloud what happens in flight. */
  callouts: boolean;
  assistant: boolean;
  /** Firmware of the simulated board: 1 is the released one, 2 the one of this branch. */
  simFirmware: 1 | 2;
  /** Baud rate for ports that are not a Teensy. */
  baud: number;
  set: (changes: Partial<Omit<Settings, "set">>) => void;
}

export const useSettings = create<Settings>()(
  persist(
    (set) => ({
      callouts: false,
      assistant: false,
      simFirmware: 2,
      baud: 115_200,
      set: (changes) => set(changes),
    }),
    { name: "ember-gs", partialize: ({ set: _, ...values }) => values },
  ),
);
