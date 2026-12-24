import type { BurnFacts, ControllerSpec, LoopAnalysis, LoopSweep, PhaseBudget } from "../api/types";
import { formatNumber } from "../lib/format";
import type { Tone } from "../ui";
import { decibels, factorOf, MARGIN_LIST, marginAt, MARGINS, steers, type MarginId } from "./margins";

/** What an analysis means for the person who builds the rocket. */

export interface Remedy {
  label: string;
  apply: (controller: ControllerSpec) => ControllerSpec;
}

export interface Verdict {
  tone: Tone;
  title: string;
  text: string;
  /** What it leaves open. */
  caveat?: string;
  /** A change of the gains that helps, ready to be made. */
  remedy?: Remedy;
}

export function verdictOf(analysis: LoopAnalysis, controller: ControllerSpec): Verdict {
  const { sweep, burn } = analysis;
  if (!steers(analysis)) return { tone: "neutral", title: "This controller does not move the nozzle", text: "It gave no command at any time of the burn." };
  const remedy = remedyFor(controller, sweep, burn);
  const lost = unstableSpans(sweep);
  if (lost.length > 0) return { ...unstable(analysis, lost, controller), remedy };
  const everywhere = (limit: "good" | "least") => MARGIN_LIST.every((m) => sweep.time.every((_, i) => !sweep.steers[i] || marginAt(sweep, m, i) >= m[limit]));
  const good = everywhere("good");
  const thin = thinnest(sweep);
  return {
    tone: good ? "ok" : "warn",
    title: `Stable through the whole burn, ${good ? "with room to spare" : everywhere("least") ? "with little to spare" : "but only just"}`,
    text: `Least to spare ${moment(sweep.time[thin.i]!, burn)}: ${LEFT[thin.id](thin.value)} ${causeOf(thin.id, analysis, thin.i)}`,
    remedy,
  };
}

/** What would end the stability, for each margin. */
const LEFT: Record<MarginId, (value: number) => string> = {
  up: (db) => `the gains may rise by ${percent(factorOf(db) - 1)}.`,
  down: (db) => `the gains may fall by ${percent(1 - factorOf(-db))}.`,
  phase: (deg) => `${formatNumber(deg, 2)}° of phase.`,
  delay: (s) => `${formatNumber(1000 * s, 2)} ms of delay.`,
  disc: (disc) => `gain and phase may be off by ${percent((2 + disc) / (2 - disc) - 1)} and ${formatNumber((360 / Math.PI) * Math.atan(disc / 2), 2)}° at once.`,
};

const percent = (share: number): string => `${formatNumber(100 * share, 2)} %`;

/** Who is to blame for a thin margin. */
function causeOf(id: MarginId, { burn, phase }: LoopAnalysis, i: number): string {
  if (id === "down") return `At ${formatNumber(burn.speed[i], 2)} m/s it takes ${formatNumber(burn.tipping[i]! / burn.authority[i]!, 2)}° of nozzle to hold each degree of tilt against the air.`;
  const taker = phase && mainTaker(phase);
  return taker ? `${TAKERS[taker].blame} is what limits it.` : "";
}

export const TAKERS = {
  servo: { label: "Servo lag", blame: "The lag of the servo", hint: "The nozzle follows its command with the lag of the servo. A faster servo or a shorter linkage takes less." },
  delay: { label: "Delay", blame: "The delay from sensor to servo", hint: "Computing time and the wait for the next servo pulse. A digital servo with a higher pulse rate takes less." },
  sampling: { label: "Control rate", blame: "The control rate", hint: "Every command is held until the next one. A higher control rate takes less." },
} as const;

/** What takes most of the phase that the controller gains. */
const mainTaker = (phase: PhaseBudget): keyof typeof TAKERS => (["servo", "delay", "sampling"] as const).reduce((a, b) => (phase[b] < phase[a] ? b : a));

/** The margin that is smallest compared with what is good, and when. */
function thinnest(sweep: LoopSweep): { id: MarginId; i: number; value: number } {
  let found = { id: "disc" as MarginId, i: 0, value: Infinity, share: Infinity };
  sweep.time.forEach((_, i) => {
    if (!sweep.steers[i]) return;
    // The disc margin sums up the others, so it is only named when it says something they do not.
    for (const m of MARGIN_LIST) {
      const value = marginAt(sweep, m, i);
      const share = (value / m.good) * (m.id === "disc" ? 1.25 : 1);
      if (share < found.share) found = { id: m.id, i, value, share };
    }
  });
  return found;
}

// --- unstable ------------------------------------------------------------------------------------------

/** Stretches of the burn in which the controller steers and the loop is unstable, as first and last instant. */
export function unstableSpans({ steers: steering, stable }: LoopSweep): [number, number][] {
  const spans: [number, number][] = [];
  stable.forEach((ok, i) => {
    if (ok || !steering[i]) return;
    const last = spans.at(-1);
    if (last && last[1] === i - 1) last[1] = i;
    else spans.push([i, i]);
  });
  return spans;
}

/** A tilt that grows by less than this factor does no harm. */
export const HARMLESS = 2;

function unstable({ sweep, burn, growth }: LoopAnalysis, spans: [number, number][], controller: ControllerSpec): Omit<Verdict, "remedy"> {
  const { time } = sweep;
  const step = (time.at(-1)! - time[0]!) / Math.max(1, time.length - 1);
  const lasting = step * spans.reduce((sum, [a, b]) => sum + b - a + 1, 0);
  const [first, last] = [spans[0]![0], spans.at(-1)![1]];
  const judged = sweep.steers.filter(Boolean).length;
  const seconds = `${formatNumber(lasting, lasting < 1 ? 1 : 2)} s`;
  const title =
    lasting > (judged - 0.5) * step ? "Unstable through the whole burn"
    : spans.length > 1 ? `Unstable for ${seconds} of the burn`
    : last >= time.length - 2 && lasting > 0.3 ? `Unstable from ${formatNumber(time[first], 2)} s to burnout`
    : lasting < 0.5 ? `Unstable for ${seconds} ${moment((time[first]! + time[last]!) / 2, burn)}`
    : `Unstable from ${formatNumber(time[first], 2)} to ${formatNumber(time[last], 2)} s`;
  const lost = spans.flatMap(([a, b]) => Array.from({ length: b - a + 1 }, (_, k) => a + k));
  const text = `${growthText(growth)} ${directionText(sweep, lost, "kp" in controller)}`;
  // A network answers larger tilts less than proportionally, so what grows at first may stay small.
  if (controller.type === "policy") return { tone: "warn", title, text, caveat: "That is about small tilts. The policy may still hold the rocket, with a nozzle that never rests; try it." };
  return { tone: growth < HARMLESS ? "warn" : "danger", title, text };
}

function growthText(growth: number): string {
  if (growth < 1.1) return "A tilt hardly grows in so short a time, so a flight survives it, with nothing to spare.";
  if (growth < HARMLESS) return `A small tilt grows by ${percent(growth - 1)} meanwhile, which a flight survives, with nothing to spare.`;
  return growth < 100 ? `A small tilt grows ${formatNumber(growth, 2)}-fold.` : "A small tilt grows more than a hundredfold: the rocket turns over.";
}

/** Whether the controller answers too strongly or too weakly at the unstable instants, and by how much. `gains`: it has some that people set. */
function directionText(sweep: LoopSweep, lost: readonly number[], gains: boolean): string {
  if (lost.some((i) => sweep.least_gain[i] == null || sweep.most_gain[i] == null)) return gains ? "No common factor on the gains would hold it." : "It would not hold the rocket if it answered more or less strongly, either.";
  const [least, most] = [Math.max(...lost.map((i) => sweep.least_gain[i]!)), Math.min(...lost.map((i) => sweep.most_gain[i]!))];
  if (most < 1 && least > 1) return gains ? "The gains are too high at one time and too low at another, so no fixed gains of this proportion will do." : "It answers a tilt too strongly at one time and too weakly at another.";
  if (most < 1) return gains ? `The gains are too high: servo and delay allow ${percent(most)} of them.` : `It answers a tilt too strongly: servo and delay allow ${percent(most)} of that.`;
  return `${gains ? "The gains are too low" : "It answers a tilt too weakly"} to hold the rocket against the air. It takes at least ${formatNumber(least, 2)} times as much.`;
}

/** Names a moment by what happens then. */
export function moment(time: number, { time: times, thrust }: BurnFacts): string {
  const peak = times[thrust.indexOf(Math.max(...thrust))]!;
  if (Math.abs(time - peak) < 0.16) return "at the thrust peak";
  if (time > times.at(-1)! - 0.16) return "at burnout";
  return `at ${formatNumber(time, 2)} s`;
}

// --- what helps -------------------------------------------------------------------------------------------

/** dB that a change has to bring to be worth proposing. */
const WORTHWHILE = 0.7;
/** Largest factor of a schedule over its average; mirrors control/pid.py. */
const LARGEST_SCALE = 4;

/** Room above and below the gains at every instant, dB; null if at some instant no gain would do. */
function roomOf(sweep: LoopSweep): { up: number; down: number }[] | null {
  const room = [];
  for (let i = 0; i < sweep.time.length; i++) {
    if (!sweep.steers[i]) continue;
    const [least, most] = [sweep.least_gain[i], sweep.most_gain[i]];
    if (sweep.stable[i]) room.push({ up: most == null ? Infinity : decibels(most), down: least ? -decibels(least) : Infinity });
    else if (least == null || most == null) return null;
    else room.push({ up: decibels(most), down: -decibels(least) });
  }
  return room;
}

/** The common factor on the gains, dB, that leaves the most room on both sides, and how much that is. */
function centred(room: readonly { up: number; down: number }[]): { shift: number; left: number } {
  const [up, down] = [Math.min(...room.map((r) => r.up)), Math.min(...room.map((r) => r.down))];
  if (!Number.isFinite(up) || !Number.isFinite(down)) return { shift: 0, left: Math.min(up, down) };
  return { shift: (up - down) / 2, left: (up + down) / 2 };
}

/** What would leave more room, for controllers whose gains can simply be changed. */
function remedyFor(controller: ControllerSpec, sweep: LoopSweep, burn: BurnFacts): Remedy | undefined {
  if (!("kp" in controller)) return undefined;
  const room = roomOf(sweep);
  if (!room || room.length === 0) return undefined;
  const present = Math.min(...room.map(({ up, down }) => Math.min(up, down)));
  if (present >= MARGINS.up.good) return undefined;
  const { shift, left } = centred(room);
  if (controller.type === "pid" && controller.schedule === "none") {
    const steady = scheduled(sweep, burn, room);
    if (steady > Math.max(left, present) + WORTHWHILE) return { label: "Let the gains follow the thrust", apply: (c) => ({ ...c, schedule: "authority" }) as ControllerSpec };
  }
  const factor = Number(factorOf(shift).toPrecision(2));
  if (left < present + WORTHWHILE || left <= 0) return undefined;
  return { label: `Multiply the gains by ${factor}`, apply: (c) => scaled(c, factor) };
}

/** Room that would be left with a schedule, once it is centred, dB. */
function scheduled({ steers: steering }: LoopSweep, { time, authority }: BurnFacts, room: readonly { up: number; down: number }[]): number {
  let sum = 0;
  for (let i = 1; i < time.length; i++) sum += 0.5 * (authority[i]! + authority[i - 1]!) * (time[i]! - time[i - 1]!);
  const average = sum / (time.at(-1)! - time[0]!);
  const factors = authority.filter((_, i) => steering[i]).map((a) => decibels(average / Math.max(a, average / LARGEST_SCALE)));
  return centred(room.map(({ up, down }, i) => ({ up: up - factors[i]!, down: down + factors[i]! }))).left;
}

/** All gains by the same factor, to three digits. */
function scaled(controller: ControllerSpec, factor: number): ControllerSpec {
  if (!("kp" in controller)) return controller;
  const times = (gain: number) => Number((gain * factor).toPrecision(3));
  return { ...controller, kp: times(controller.kp), ki: times(controller.ki), kd: times(controller.kd) };
}
