/**
 * Exponential moving average with the bias of its start removed, so that a curve begins at
 * its first value. `amount` is the weight of the past, from 0 (off) to just below 1.
 */
export function smooth(values: readonly number[], amount: number): number[] {
  if (amount <= 0) return [...values];
  let sum = 0;
  let weight = 0;
  return values.map((v) => {
    sum = amount * sum + (1 - amount) * v;
    weight = amount * weight + (1 - amount);
    return sum / weight;
  });
}
