/** How well `text` answers a typed `query`: 0 when a word is missing, higher is better. */
export function score(text: string, query: string): number {
  const haystack = text.toLowerCase();
  let total = 1;
  for (const word of query.toLowerCase().split(/\s+/).filter(Boolean)) {
    const at = haystack.indexOf(word);
    if (at < 0) return 0;
    const startsWord = at === 0 || /[^a-z0-9]/.test(haystack[at - 1]!);
    total += (startsWord ? 10 : 1) + (at === 0 ? 5 : 0);
  }
  return total;
}
