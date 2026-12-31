import { expect, test } from "vitest";
import { parseMarkdown, parseSpans } from "./markdown";

const paragraph = (text: string) => ({ kind: "paragraph", text });

test("paragraphs, headings, code and rules", () => {
  expect(parseMarkdown("# Ready\nOne line\nand the next.\n\n```cpp\nif (a) {\n\n  b();\n}\n```\n***\nEnd")).toEqual([
    { kind: "heading", level: 1, text: "Ready" }, paragraph("One line\nand the next."), { kind: "code", text: "if (a) {\n\n  b();\n}" }, { kind: "rule" }, paragraph("End"),
  ]);
  // While it is still being written, the end of the code is missing.
  expect(parseMarkdown("Look:\n```\na | b\n- c")).toEqual([paragraph("Look:"), { kind: "code", text: "a | b\n- c" }]);
});

test("lists with lists in them, blank lines and text that goes on", () => {
  expect(parseMarkdown("Do this:\n1. Stand it up.\n   - Two seconds\n   - still\n\n2. Arm it\nand go.\n\nThat is all.")).toEqual([
    paragraph("Do this:"),
    {
      kind: "list", ordered: true, start: 1,
      items: [
        [paragraph("Stand it up."), { kind: "list", ordered: false, start: 1, items: [[paragraph("Two seconds")], [paragraph("still")]] }],
        [paragraph("Arm it\nand go.")],
      ],
    },
    paragraph("That is all."),
  ]);
  expect(parseMarkdown("- a\n\n  more of a\n- b\n\n1. c")).toMatchObject([{ items: [[paragraph("a"), paragraph("more of a")], [paragraph("b")]] }, { ordered: true }]);
});

test("tables", () => {
  expect(parseMarkdown("| Check | Value |\n| :-- | --: |\n| Battery | 8.1 V |\n| a \\| b |\nAfter")).toEqual([
    { kind: "table", align: ["left", "right"], head: ["Check", "Value"], rows: [["Battery", "8.1 V"], ["a | b"]] }, paragraph("After"),
  ]);
  expect(parseMarkdown("a | b\nno table")).toEqual([paragraph("a | b\nno table")]);
});

test("emphasis and code, and what only looks like it", () => {
  expect(parseSpans("**Not `ready`**, *yet*")).toEqual([{ kind: "strong", spans: ["Not ", { kind: "code", text: "ready" }] }, ", ", { kind: "em", spans: ["yet"] }]);
  expect(parseSpans("2 * 3 * 4, servo_low_cdeg, **still being wri")).toEqual(["2 * 3 * 4, servo_low_cdeg, **still being wri"]);
  expect(parseSpans("`**a**` \\*b\\*")).toEqual([{ kind: "code", text: "**a**" }, " *b*"]);
});

test("only links to the web are links, and HTML is text", () => {
  expect(parseSpans("[docs](https://example.com/a_(b)) and https://example.com/c.")).toEqual([
    { kind: "link", text: "docs", href: "https://example.com/a_(b)" }, " and ", { kind: "link", text: "https://example.com/c", href: "https://example.com/c" }, ".",
  ]);
  const text = '[x](javascript:alert(1)) [y](/api/disconnect) <img src=x onerror="alert(1)">';
  expect(parseSpans(text)).toEqual([text]);
});
