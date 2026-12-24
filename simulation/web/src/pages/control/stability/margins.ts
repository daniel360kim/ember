import type { LoopAnalysis, LoopSweep } from "../../../api/types";
import type { UnitMeta } from "../../../lib/units";
import type { Tone } from "../../../ui";

/** What a loop can take before it goes unstable, and how much of it is enough. */

export type MarginId = "up" | "down" | "phase" | "delay" | "disc";

export interface MarginInfo {
  id: MarginId;
  label: string;
  unit: UnitMeta;
  /** Enough for a rocket that is not quite as it was modelled. Launch vehicles are designed to 6 dB and 30°. */
  good: number;
  /** Below this, the usual differences between two rockets of the same design can make it unstable. */
  least: number;
  hint: string;
  from: keyof LoopSweep;
}

const MILLISECONDS: UnitMeta = { unit: "s", display_unit: "ms", display_scale: 1000 };

export const MARGINS: Record<MarginId, MarginInfo> = {
  up: {
    id: "up", label: "Gain up", unit: { unit: "dB" }, good: 6, least: 3, from: "gain_margin_db",
    hint: "How much all gains together may rise before the rocket swings itself out of control. More thrust or less inertia than expected does the same. 6 dB, twice as much, is good; 3 dB is the least.",
  },
  down: {
    id: "down", label: "Gain down", unit: { unit: "dB" }, good: 6, least: 3, from: "gain_reduction_db",
    hint: "How much all gains may fall before the air turns the rocket over. Only an unstable rocket has such a limit. 6 dB, half as much, is good; 3 dB is the least.",
  },
  phase: {
    id: "phase", label: "Phase", unit: { unit: "deg" }, good: 30, least: 20, from: "phase_margin_deg",
    hint: "How much later the answer may come, as an angle of the oscillation that would result. 30° is good, 20° the least. With less, every correction overshoots several times.",
  },
  delay: {
    id: "delay", label: "Delay", unit: MILLISECONDS, good: 0.02, least: 0.01, from: "delay_margin",
    hint: "How much more time may pass between measuring and moving the nozzle. A servo takes a command every 20 ms, so that much should be left.",
  },
  disc: {
    id: "disc", label: "Disc margin", unit: {}, good: 0.5, least: 0.3, from: "disc_margin",
    hint: "Everything at once: gain and phase off at the same time, in both axes. 0.5 stands for a gain that is wrong by a factor of 1.7 together with 28° of phase, 0.3 for 1.35 and 17°.",
  },
};

export const MARGIN_LIST = Object.values(MARGINS);

/** A margin at one instant: Infinity where nothing limits it, NaN in an unstable loop. */
export function marginAt(sweep: LoopSweep, { from }: MarginInfo, i: number): number {
  if (!sweep.stable[i]) return NaN;
  return (sweep[from][i] as number | null) ?? Infinity;
}

/** Whether a loop is unstable because the nozzle answers too weakly. Phase and delay have nothing to do with that. */
export const isWeak = ({ stable, least_gain: least }: LoopSweep, i: number): boolean => !stable[i] && (least[i] ?? 0) > 1;

/** What an unstable loop lacks at the instant in detail, as a negative margin, NaN if this margin has no part in it; null for a stable loop. */
export function shortfall({ sweep, phase }: LoopAnalysis, { id }: MarginInfo, i: number): number | null {
  if (sweep.stable[i]) return null;
  if (isWeak(sweep, i) && (id === "phase" || id === "delay")) return NaN;
  const [least, most] = [sweep.least_gain[i], sweep.most_gain[i]];
  switch (id) {
    case "up":
      return most == null ? NaN : decibels(most);
    case "down":
      return least == null ? NaN : -decibels(least);
    case "phase":
      return phase && phase.margin < 0 ? phase.margin : NaN;
    case "delay":
      return phase && phase.margin < 0 ? (phase.margin * Math.PI) / 180 / phase.frequency : NaN;
    case "disc":
      return 0;
  }
}

export const toneOf = ({ good, least }: MarginInfo, value: number): Tone => (value >= good ? "ok" : value >= least ? "warn" : "danger");

/** Number of the instant nearest to a time. */
export function instantAt(times: readonly number[], time: number): number {
  let best = 0;
  times.forEach((t, i) => Math.abs(t - time) < Math.abs(times[best]! - time) && (best = i));
  return best;
}

/** "×1.35" for 2.6 dB. */
export const factorOf = (db: number): number => 10 ** (db / 20);
export const decibels = (factor: number): number => 20 * Math.log10(factor);

/** Whether the controller commands anything at some time. */
export const steers = ({ sweep }: LoopAnalysis): boolean => sweep.steers.some(Boolean);
