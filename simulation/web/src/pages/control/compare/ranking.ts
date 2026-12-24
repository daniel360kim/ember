import { formatNumber } from "../../../lib/format";
import { SERIES } from "../../../lib/theme";
import { angleOf, type Angle, type Comparison, type Contender, type Measure, type Pair } from "./comparison";

/** What a comparison says: who is best, by how much, and whether that could be chance. */

export interface Ranked {
  contender: Contender;
  /** Fixed by the order in which they were entered. */
  color: string;
}

const median = (contender: Contender, measure: string): number => contender.numbers[measure]?.p50 ?? Infinity;

/** Best first: whoever holds more flights, and of equals the one with less tilt. */
export function ranked({ contenders, measures }: Comparison): Ranked[] {
  const angle = `${angleOf(measures)}_rms_deg`;
  return contenders.map((contender, i) => ({ contender, color: SERIES[i % SERIES.length]! })).sort((a, b) => b.contender.held.rate - a.contender.held.rate || median(a.contender, angle) - median(b.contender, angle));
}

/** Names of the contenders with the best median of a measure, if there is a difference worth mentioning. */
export function bestIn({ contenders }: Comparison, measure: string, { better }: Measure): Set<string> {
  const known = contenders.flatMap((c) => (c.numbers[measure]?.p50 === undefined ? [] : [{ name: c.name, value: better * c.numbers[measure].p50 }]));
  if (known.length < 2) return new Set();
  const top = Math.max(...known.map((k) => k.value));
  const near = known.filter((k) => Math.abs(k.value - top) <= 0.01 * Math.abs(top));
  return near.length === known.length ? new Set() : new Set(near.map((k) => k.name));
}

/** A pair as seen by one of the two. */
export interface Against {
  other: string;
  onlyThis: number;
  onlyOther: number;
  both: number;
  chance: number;
  angle: Angle;
  /** This one minus the other, for a measure. */
  difference: (measure: string) => { mean: number; low: number; high: number; betterShare: number } | null;
}

export function against(pairs: readonly Pair[], name: string): Against[] {
  return pairs.flatMap((pair): Against[] => {
    if (pair.first !== name && pair.second !== name) return [];
    const first = pair.first === name;
    return [
      {
        other: first ? pair.second : pair.first, onlyThis: first ? pair.only_first : pair.only_second, onlyOther: first ? pair.only_second : pair.only_first, both: pair.both, chance: pair.p_value, angle: angleOf(pair.differences),
        difference: (measure) => {
          const d = pair.differences[measure];
          if (!d) return null;
          const [low, high] = d.interval;
          return first ? { mean: d.mean, low, high, betterShare: d.first_better } : { mean: -d.mean, low: -high, high: -low, betterShare: 1 - d.first_better };
        },
      },
    ];
  });
}

/** Below this, a difference in flights held is not taken for chance. */
export const SURE = 0.05;

/** Whether one is better than the other beyond chance: by the flights it holds, else by the tilt where both do. */
export function judged(versus: Against): "better" | "worse" | "equal" {
  if (versus.chance < SURE) return versus.onlyThis > versus.onlyOther ? "better" : "worse";
  const angle = versus.difference(`${versus.angle}_rms_deg`);
  return !angle || (angle.low <= 0 && angle.high >= 0) ? "equal" : angle.mean < 0 ? "better" : "worse";
}

/** The angle in the middle of a sentence. */
export const ANGLES: Record<Angle, string> = { tilt: "tilt", error: "attitude error" };

/** What it means that a rocket was held; mirrors judge in ember_sim/control/evaluate.py. `within`: deg. */
export const heldText = (angle: Angle, within: number): string =>
  `Share of the flights in which the nose stays within ${formatNumber(within, 3)}° of ${angle === "tilt" ? "the vertical" : "where the guidance wants it"}, from leaving the pad, rail or rod to burnout`;

export const percent = (share: number): string => `${formatNumber(100 * share, 3)} %`;
const degrees = (value: number): string => `${formatNumber(Math.abs(value), 2)}°`;

/** The headline: who wins, and whether that is certain. */
export function headline(comparison: Comparison): { sure: boolean; title: string; text: string } {
  const [first, second] = ranked(comparison);
  if (!first) return { sure: false, title: "No flights yet", text: "" };
  const { name, held } = first.contender;
  if (!second) return { sure: true, title: `${name} holds ${percent(held.rate)} of the flights`, text: `With ${comparison.flights} flights the true share is ${percent(held.interval[0])} or more.` };
  const other = second.contender.name;
  const versus = against(comparison.pairs, name).find((a) => a.other === other)!;
  const calmer = () => {
    const less = degrees(versus.difference(`${versus.angle}_rms_deg`)!.mean);
    return versus.angle === "tilt" ? `tilts ${less} less` : `is ${less} closer to its reference`;
  };
  const lead = versus.onlyThis - versus.onlyOther;
  const more = `${lead} more ${lead === 1 ? "flight" : "flights"}`;
  if (versus.chance < SURE) return { sure: true, title: `${name} is the best`, text: `It holds ${more} of ${comparison.flights} than ${other}. That is not chance.` };
  const [holds, both] = lead === 0 ? [`as many flights as ${other}`, "It holds as many flights as the other"] : [`${more} than ${other}, which could be chance`, `${name} holds ${more}, which could be chance`];
  switch (judged(versus)) {
    case "better":
      return { sure: true, title: `${name} is the best`, text: `It holds ${holds}, and ${calmer()} where both hold.` };
    case "worse":
      return { sure: true, title: `${other} is calmer than ${name}`, text: `${both}. Where both hold, ${other} ${calmer()}.` };
    case "equal":
      return { sure: false, title: `${name} and ${other} are about equal`, text: `${name} holds ${holds}. The ${ANGLES[versus.angle]} does not tell them apart. More flights might.` };
  }
}

/** Share of the flights below a value, from none at zero to `end`. A flight without a number counts as one that is never below. */
export function cumulative(values: readonly (number | null)[], end: number): { x: number[]; y: number[] } {
  const known = values.filter((v): v is number => v !== null).sort((a, b) => a - b);
  const share = (n: number) => n / Math.max(1, values.length);
  const rest = end > (known.at(-1) ?? 0) ? [end] : [];
  return { x: [0, ...known, ...rest], y: [0, ...known.map((_, i) => share(i + 1)), ...rest.map(() => share(known.length))] };
}
