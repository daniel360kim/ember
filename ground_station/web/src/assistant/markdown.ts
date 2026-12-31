/**
 * The part of Markdown that language models write, as data. Markdown.tsx draws it with ordinary elements, so whatever a model
 * writes stays text: HTML is shown as it is, and pictures are not loaded.
 */

export type Align = "left" | "right" | "center";

export type Block =
  | { kind: "paragraph"; text: string }
  | { kind: "heading"; level: number; text: string }
  | { kind: "code"; text: string }
  | { kind: "list"; ordered: boolean; start: number; items: Block[][] }
  | { kind: "quote"; blocks: Block[] }
  | { kind: "table"; align: Align[]; head: string[]; rows: string[][] }
  | { kind: "rule" };

export type Span = string | { kind: "code"; text: string } | { kind: "strong" | "em"; spans: Span[] } | { kind: "link"; text: string; href: string };

const FENCE = /^\s{0,3}(`{3,}|~{3,})/;
const HEADING = /^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/;
const RULE = /^\s{0,3}([-*_])(?:\s*\1){2,}\s*$/;
const QUOTE = /^\s{0,3}> ?/;
const ITEM = /^(\s*)([-*+]|\d{1,9}[.)])(\s+|$)/;
const DELIMITERS = /^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$/;

const cells = (line: string): string[] => line.trim().replace(/^\|/, "").replace(/(?<!\\)\|$/, "").split(/(?<!\\)\|/).map((cell) => cell.trim().replaceAll("\\|", "|"));
const isTable = (lines: readonly string[], i: number): boolean =>
  lines[i]!.includes("|") && DELIMITERS.test(lines[i + 1] ?? "") && cells(lines[i]!).length === cells(lines[i + 1]!).length;
const indentOf = (line: string): number => line.length - line.trimStart().length;

/** Whether a paragraph ends before this line. */
const beginsBlock = (lines: readonly string[], i: number): boolean => {
  const line = lines[i]!;
  return !line.trim() || FENCE.test(line) || HEADING.test(line) || RULE.test(line) || QUOTE.test(line) || ITEM.test(line) || isTable(lines, i);
};

export function parseMarkdown(text: string): Block[] {
  return blocksOf(text.replaceAll("\r\n", "\n").split("\n"));
}

function blocksOf(lines: readonly string[]): Block[] {
  const blocks: Block[] = [];
  let i = 0;
  /** The lines from here on for as long as they fit. */
  const take = (fits: (line: string, at: number) => boolean): string[] => {
    const from = i;
    while (i < lines.length && fits(lines[i]!, i)) i++;
    return lines.slice(from, i);
  };
  while (i < lines.length) {
    const line = lines[i]!;
    const fence = FENCE.exec(line)?.[1];
    const heading = HEADING.exec(line);
    if (!line.trim()) {
      i++;
    } else if (fence) {
      i++;
      const code = take((l) => !l.trim().startsWith(fence)); // to the end while it is still being written
      i++;
      blocks.push({ kind: "code", text: code.join("\n") });
    } else if (heading) {
      i++;
      blocks.push({ kind: "heading", level: heading[1]!.length, text: heading[2]! });
    } else if (RULE.test(line)) {
      i++;
      blocks.push({ kind: "rule" });
    } else if (QUOTE.test(line)) {
      blocks.push({ kind: "quote", blocks: blocksOf(take((l) => QUOTE.test(l)).map((l) => l.replace(QUOTE, ""))) });
    } else if (ITEM.test(line)) {
      const [list, next] = listAt(lines, i);
      blocks.push(list);
      i = next;
    } else if (isTable(lines, i)) {
      const align = cells(lines[i + 1]!).map((c): Align => (c.endsWith(":") ? (c.startsWith(":") ? "center" : "right") : "left"));
      i += 2;
      const rows = take((l) => l.includes("|")).map(cells);
      blocks.push({ kind: "table", align, head: cells(line), rows });
    } else {
      const from = i;
      const paragraph = take((_, at) => at === from || !beginsBlock(lines, at));
      blocks.push({ kind: "paragraph", text: paragraph.map((l) => l.trim()).join("\n") });
    }
  }
  return blocks;
}

/** The list that begins at a line, and the line after it. */
function listAt(lines: readonly string[], from: number): [Block, number] {
  const first = ITEM.exec(lines[from]!)!;
  const indent = first[1]!.length;
  const ordered = /\d/.test(first[2]!);
  const items: Block[][] = [];
  let i = from;
  for (;;) {
    const marker = i < lines.length ? ITEM.exec(lines[i]!) : null;
    if (!marker || Math.abs(marker[1]!.length - indent) > 1 || /\d/.test(marker[2]!) !== ordered || RULE.test(lines[i]!)) break;
    const body = [lines[i]!.slice(marker[0].length)];
    for (i++; i < lines.length; i++) {
      const line = lines[i]!;
      // What belongs to the item is indented, or goes on with its text.
      const next = lines.slice(i).find((l) => l.trim());
      if (line.trim() ? indentOf(line) <= indent + 1 && (!lines[i - 1]!.trim() || beginsBlock(lines, i)) : !next || indentOf(next) <= indent + 1) break;
      body.push(line.slice(Math.min(indentOf(line), marker[0].length)));
    }
    items.push(blocksOf(body));
    // A blank line between two items does not end the list.
    let after = i;
    while (after < lines.length && !lines[after]!.trim()) after++;
    if (after < lines.length && ITEM.test(lines[after]!)) i = after;
  }
  return [{ kind: "list", ordered, start: ordered ? parseInt(first[2]!, 10) : 1, items }, i];
}

const SPANS = new RegExp(
  [
    /\\(?<escaped>[\\`*_{}[\]()#+\-.!|<>~])/,
    /(?<ticks>`+)(?<code>.+?)(?<!`)\k<ticks>(?!`)/,
    /\*\*(?=\S)(?<strong>.+?)(?<=\S)\*\*(?!\*)/,
    /(?<!\w)__(?=\S)(?<strong2>.+?)(?<=\S)__(?!\w)/,
    /\*(?=[^\s*])(?<em>.+?)(?<=[^\s*])\*(?!\*)/,
    /(?<!\w)_(?=[^\s_])(?<em2>.+?)(?<=[^\s_])_(?!\w)/,
    /!?\[(?<text>[^\]]*)\]\((?<href>[^()\s]*(?:\([^()\s]*\)[^()\s]*)*)(?:\s[^)]*)?\)/,
    /(?<url>https?:\/\/[^\s<>"`)\]]+[^\s<>"`)\].,;:!?])/,
  ].map((r) => r.source).join("|"),
  "gs",
);

/** What stands in a line: emphasis, code and links. A link that does not lead to the web stays text. */
export function parseSpans(text: string): Span[] {
  const spans: Span[] = [];
  const say = (more: string) => {
    if (typeof spans.at(-1) === "string") spans[spans.length - 1] += more;
    else if (more) spans.push(more);
  };
  let end = 0;
  for (const match of text.matchAll(SPANS)) {
    const g = match.groups!;
    say(text.slice(end, match.index));
    end = match.index + match[0].length;
    const strong = g.strong ?? g.strong2;
    const em = g.em ?? g.em2;
    if (g.escaped) say(g.escaped);
    else if (g.code !== undefined) spans.push({ kind: "code", text: /^ .*\S.* $/s.test(g.code) ? g.code.slice(1, -1) : g.code });
    else if (strong) spans.push({ kind: "strong", spans: parseSpans(strong) });
    else if (em) spans.push({ kind: "em", spans: parseSpans(em) });
    else if (g.url) spans.push({ kind: "link", text: g.url, href: g.url });
    else if (/^https?:\/\//i.test(g.href ?? "")) spans.push({ kind: "link", text: g.text || g.href!, href: g.href! });
    else say(match[0]);
  }
  say(text.slice(end));
  return spans;
}
