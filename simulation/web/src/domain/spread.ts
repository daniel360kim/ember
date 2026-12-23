/**
 * Moves labels that want to stand at `wanted` (ascending) at least `width` apart, each as
 * little as possible, and inside `from` to `to` if they fit.
 */
export function spread(wanted: readonly number[], width: number, from: number, to: number): number[] {
  // Labels that would overlap stand side by side around the middle of where they want to be.
  const groups: { sum: number; count: number }[] = [];
  const middle = (group: { sum: number; count: number }) => group.sum / group.count;
  wanted.forEach((x, i) => {
    groups.push({ sum: x - i * width, count: 1 });
    while (groups.length > 1 && middle(groups.at(-2)!) > middle(groups.at(-1)!)) {
      const { sum, count } = groups.pop()!;
      const group = groups.at(-1)!;
      group.sum += sum;
      group.count += count;
    }
  });
  const last = wanted.length - 1;
  return groups
    .flatMap((group) => new Array<number>(group.count).fill(middle(group)))
    .map((x, i) => Math.max(from + i * width, Math.min(to - (last - i) * width, x + i * width)));
}
