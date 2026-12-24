import type { Installation } from "../../../api/types";

/** A line of a file that goes, by its number before, or one that comes, by its number after all the changes above it. */
export interface ChangedLine {
  sign: "+" | "−";
  line: number;
  text: string;
}

/** Changes to a file as people know them from a diff. */
export function changedLines(edits: NonNullable<Installation["edits"]>): ChangedLine[] {
  let added = 0;
  return edits.flatMap(({ line, old, new: text }): ChangedLine[] => {
    if (old === null) return [{ sign: "+", line: line + ++added, text }];
    return [{ sign: "−", line, text: old }, { sign: "+", line: line + added, text }];
  });
}
