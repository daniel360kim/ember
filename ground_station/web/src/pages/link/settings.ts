import { create } from "zustand";
import { persist } from "zustand/middleware";

interface LinkSettings {
  /** Order of the event log. */
  newestFirst: boolean;
}

/** Kept between visits. What is filtered is not: next time, a log with something left out would look as if nothing had happened. */
export const useLinkSettings = create<LinkSettings>()(persist((): LinkSettings => ({ newestFirst: true }), { name: "ember-gs-link" }));
