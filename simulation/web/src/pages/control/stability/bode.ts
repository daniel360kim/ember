import type { LoopAnalysis } from "../../../api/types";

/** Where the margins are found in the frequency response of a loop. Frequencies in rad/s. */

export interface Crossing {
  frequency: number;
  gainDb: number;
  phaseDeg: number;
}

export interface Crossings {
  /** Unit gain with the smallest phase margin. */
  phase: Crossing | null;
  /** Where the loop answers in step with itself: the nearest gain below 0 dB, which limits a rise, and the nearest above, which limits a fall. */
  up: Crossing | null;
  down: Crossing | null;
}

/** Response of the channel that has less phase margin. The two of a round rocket are the same. */
export function responseOf({ frequency, gain_db, phase_deg }: Pick<LoopAnalysis, "frequency" | "gain_db" | "phase_deg">): { frequency: number[]; gain: number[]; phase: number[] } {
  const channel = (c: 0 | 1) => ({ frequency, gain: gain_db.map((g) => g[c]), phase: phase_deg.map((p) => p[c]) });
  const [first, second] = [channel(0), channel(1)];
  const margin = (r: typeof first) => Math.abs(180 + (crossingsOf(r).phase?.phaseDeg ?? 0));
  return margin(second) < margin(first) - 0.1 ? second : first;
}

/** Interpolates between two samples, `share` of the way. */
function between({ frequency, gain, phase }: { frequency: readonly number[]; gain: readonly number[]; phase: readonly number[] }, i: number, share: number): Crossing {
  const mix = (values: readonly number[]) => values[i]! + share * (values[i + 1]! - values[i]!);
  return { frequency: frequency[i]! * (frequency[i + 1]! / frequency[i]!) ** share, gainDb: mix(gain), phaseDeg: mix(phase) };
}

const wrapped = (deg: number): number => ((((deg + 180) % 360) + 360) % 360) - 180;

export function crossingsOf(response: { frequency: readonly number[]; gain: readonly number[]; phase: readonly number[] }): Crossings {
  const { frequency, gain, phase } = response;
  const found: Crossings = { phase: null, up: null, down: null };
  /** Angle from the point where the loop would sustain itself. */
  const lead = phase.map((p) => wrapped(p + 180));
  for (let i = 0; i + 1 < frequency.length; i++) {
    if (Math.sign(gain[i]!) !== Math.sign(gain[i + 1]!)) {
      const at = between(response, i, gain[i]! / (gain[i]! - gain[i + 1]!));
      if (!found.phase || Math.abs(wrapped(at.phaseDeg + 180)) < Math.abs(wrapped(found.phase.phaseDeg + 180))) found.phase = at;
    }
    const [a, b] = [lead[i]!, lead[i + 1]!];
    if (Math.sign(a) !== Math.sign(b) && Math.abs(a - b) < 180) {
      const at = between(response, i, a / (a - b));
      if (at.gainDb < 0 && (!found.up || at.gainDb > found.up.gainDb)) found.up = at;
      if (at.gainDb > 0 && (!found.down || at.gainDb < found.down.gainDb)) found.down = at;
    }
  }
  return found;
}
