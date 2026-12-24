import type { Note } from "../api/types";

/** What the sentences are about that stood alone in the results of Ember up to version 2.0 beta 1, by the keys that remarks have today. */
const SENTENCES: Record<string, RegExp> = {
  unusual: /times its usual spread away/, unfinished: /has not converged/, crooked: /in such a crooked way/, contradiction: /none of these parameters can explain/, limit: /has run into its limit/, opposite: /^the opposite value/,
  edge: / of its range, /, limits: /^no design keeps all limits/, fixed: /not follow changes/,
};

const keyOf = (sentence: string): string => Object.keys(SENTENCES).find((key) => SENTENCES[key]!.test(sentence)) ?? "";

/** The remarks in a stored result, of whatever version. */
export const notesFrom = (stored: readonly (Note | string)[]): Note[] => stored.map((note) => (typeof note === "string" ? { key: keyOf(note), text: note } : note));
