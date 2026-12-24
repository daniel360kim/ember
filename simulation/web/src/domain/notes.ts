import type { Note } from "../api/types";

/** The remarks in a stored result. Those of older versions of Ember are sentences without a key. */
export const notesFrom = (stored: readonly (Note | string)[]): Note[] => stored.map((note) => (typeof note === "string" ? { key: "", text: note } : note));
