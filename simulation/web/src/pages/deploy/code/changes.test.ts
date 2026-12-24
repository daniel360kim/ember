import { expect, test } from "vitest";
import { changedLines } from "./changes";

test("lines are numbered as in a diff: what goes as before, what comes as after", () => {
  // Applied to a file, every new line is found where its number says.
  const file = Array.from({ length: 12 }, (_, i) => `old ${i + 1}`);
  const edits = [{ line: 2, old: null, new: "a" }, { line: 5, old: null, new: "b" }, { line: 7, old: "old 7", new: "c" }];
  const changed = changedLines(edits);
  expect(changed.map(({ sign, line, text }) => `${sign}${line} ${text}`)).toEqual(["+3 a", "+7 b", "−7 old 7", "+9 c"]);
  const after = [...file.slice(0, 2), "a", ...file.slice(2, 5), "b", "old 6", "c", ...file.slice(7)];
  for (const { sign, line, text } of changed) expect((sign === "+" ? after : file)[line - 1]).toBe(text);
});
