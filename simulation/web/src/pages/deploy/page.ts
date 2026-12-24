import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { DeployTarget } from "../../api/types";

/** Part of a flight on screen: until the parachute is open, or down to the ground. */
export type Span = "climb" | "all";

/** Choices on this page that are kept between visits. */
interface Kept {
  target: DeployTarget;
  /** Of the C++ class. */
  className: string;
  /** How many a batch has. */
  flights: number;
  /** The batch flown last, by the origin of the board: the run, and the id that the board had then. */
  batches: Record<string, { run: string; board: string }>;
  span: Span;
}

interface PageState extends Kept {
  /** Whether the list of policies is there; null for as it suits the window. */
  paneShown: boolean | null;
  /** Rehearsals that somebody has asked for, by their keys. They take too long to be flown without being asked. */
  asked: string[];
}

export const CLASS_NAME = "PolicyController";

export const usePage = create<PageState>()(
  persist(
    (): PageState => ({ target: "cpp", className: CLASS_NAME, flights: 100, batches: {}, span: "climb", paneShown: null, asked: [] }),
    { name: "ember-studio.deploy", version: 1, partialize: ({ target, className, flights, batches, span }): Kept => ({ target, className, flights, batches, span }) },
  ),
);
