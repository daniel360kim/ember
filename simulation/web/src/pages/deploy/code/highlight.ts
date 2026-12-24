/** Colours for the C++ that Ember writes. It has no block comments, no raw strings and nothing that spans lines. */

export type TokenKind = "comment" | "directive" | "string" | "number" | "keyword" | "type" | "constant" | "plain";

export interface Token {
  kind: TokenKind;
  text: string;
}

const KEYWORDS = "auto|break|class|const|constexpr|continue|else|false|for|if|namespace|override|private|public|return|static|static_assert|static_cast|struct|template|true|typename|using|virtual|while";
const TYPES = "bool|char|double|float|int|uint32_t|void|[A-Z]\\w*(?=\\s*(?:::|[&*{]|\\s\\w))";

const TOKEN = new RegExp(
  [
    "(?<comment>//.*)", "(?<directive>^\\s*#\\w+)", '(?<string>"[^"]*"|<[a-z_]+>(?=\\s*$))', "(?<number>\\b(?:\\d+\\.?\\d*|\\.\\d+)(?:e[+-]?\\d+)?[fFuUlL]*\\b)",
    `(?<keyword>\\b(?:${KEYWORDS})\\b)`, `(?<type>\\b(?:${TYPES})\\b)`, "(?<constant>\\bk[A-Z]\\w*\\b)",
  ].join("|"),
  "g",
);

/** One line in pieces of one colour each. Together they are the line. */
export function tokensOf(line: string): Token[] {
  const tokens: Token[] = [];
  let at = 0;
  for (const match of line.matchAll(TOKEN)) {
    if (match.index > at) tokens.push({ kind: "plain", text: line.slice(at, match.index) });
    const [kind] = Object.entries(match.groups!).find(([, text]) => text !== undefined) as [TokenKind, string];
    tokens.push({ kind, text: match[0] });
    at = match.index + match[0].length;
  }
  if (at < line.length) tokens.push({ kind: "plain", text: line.slice(at) });
  return tokens;
}

/** The numbers of a table, which nobody reads. */
export interface Fold {
  /** Its first and last line, counted from 0. What lies between can be put away. */
  first: number;
  last: number;
  count: number;
}

/** Shorter tables stay open. */
const LONG = 8;

export function foldsOf(lines: readonly string[]): Fold[] {
  const folds: Fold[] = [];
  for (let first = 0; first < lines.length; first++) {
    const sizes = /^constexpr \w+ \w+((?:\[\d+\])+) = \{$/.exec(lines[first]!)?.[1];
    if (!sizes) continue;
    const last = lines.indexOf("};", first);
    if (last < 0) break;
    if (last - first > LONG) folds.push({ first, last, count: [...sizes.matchAll(/\d+/g)].reduce((product, [size]) => product * Number(size), 1) });
    first = last;
  }
  return folds;
}
