import type { Tone } from "@studio/ui";
import type { BoardInfo, Check, Checks, CheckStatus } from "@/api/types";
import { PHASES } from "@/domain/phases";

export interface Readiness {
  title: string;
  tone: Tone;
  text: string;
}

/** What somebody has to do something about, the worst first. What is still being measured is not among it. */
const ATTENTION: readonly CheckStatus[] = ["fail", "warn", "unknown"];
export const needsAttention = ({ status }: Pick<Check, "status">): boolean => ATTENTION.includes(status);

/**
 * The checks that need attention, and the others by group in the order of the station. `kept` has the checks that were wrong a
 * moment ago, with what they were: they stay where they are for a while.
 */
export function sorted(auto: readonly Check[], kept: Readonly<Record<string, CheckStatus>> = {}): { attention: Check[]; groups: { name: string; checks: Check[] }[] } {
  const rank = (c: Check) => ATTENTION.indexOf(needsAttention(c) ? c.status : kept[c.id]!);
  const attention = auto.filter((c) => needsAttention(c) || c.id in kept).toSorted((a, b) => rank(a) - rank(b));
  const groups = new Map<string, Check[]>();
  for (const c of auto) if (!attention.includes(c)) groups.set(c.group, [...(groups.get(c.group) ?? []), c]);
  return { attention, groups: [...groups].map(([name, checks]) => ({ name, checks })) };
}

const SHOWN = 4;

/** "Battery, SD card and 2 more" */
export function listed(names: readonly string[]): string {
  const rest = names.length - SHOWN;
  if (rest > 0) return `${names.slice(0, SHOWN).join(", ")} and ${rest} more`;
  return names.length < 2 ? (names[0] ?? "") : `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`;
}

/** The answer to "is the rocket ready?". `refusal` is the only thing that stands in the way of arming; everything else is advice. */
export function readinessOf({ phase }: Pick<BoardInfo, "phase">, refusal: string | null, { auto, manual }: Pick<Checks, "auto" | "manual">): Readiness {
  if (phase && phase !== "IDLE" && phase !== "ERROR") return { title: PHASES[phase].word, tone: PHASES[phase].tone, text: PHASES[phase].about };
  const testing = auto.some((c) => c.id === "tests" && c.status === "busy");
  if (refusal !== null) return testing ? { title: "Wait", tone: "accent", text: refusal } : { title: "Cannot be armed", tone: "danger", text: refusal };
  const titles = (...of: CheckStatus[]) => auto.filter((c) => of.includes(c.status)).map((c) => c.title);
  const failed = titles("fail");
  if (failed.length > 0) return { title: "Not ready", tone: "danger", text: `Not in order: ${listed(failed)}. The board would arm all the same.` };
  const doubtful = titles("warn", "unknown");
  if (doubtful.length > 0) return { title: "Look first", tone: "warn", text: `Nothing has failed. Look at ${listed(doubtful)}.` };
  const busy = titles("busy");
  if (busy.length > 0) return { title: "Wait", tone: "accent", text: `Still being checked: ${listed(busy)}.` };
  const open = manual.filter((m) => !m.done).length;
  if (open > 0) return { title: "Your list", tone: "warn", text: `All checks are in order. ${open === 1 ? "One item" : `${open} items`} on your own list ${open === 1 ? "is" : "are"} not ticked.` };
  return { title: "Ready", tone: "ok", text: "All checks are in order and your list is done." };
}
