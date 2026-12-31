import type { EventRow } from "@/api/types";

export type EventKind = EventRow["kind"];

export const KINDS: Record<EventKind, { word: string; many: string }> = {
  phase: { word: "Phase", many: "Phases" },
  command: { word: "Command", many: "Commands" },
  link: { word: "Connection", many: "Connection" },
  alert: { word: "Alert", many: "Alerts" },
  test: { word: "Test", many: "Tests" },
  app: { word: "Program", many: "Program" },
};

/** Something that went wrong. Being armed is amber too, but no problem. */
export const isProblem = (event: EventRow): boolean => event.tone === "danger" || (event.tone === "warn" && event.kind !== "phase");

export interface EventFilter {
  /** None means all of them. */
  kinds: ReadonlySet<EventKind>;
  text: string;
  problems: boolean;
}

export const NO_FILTER: EventFilter = { kinds: new Set(), text: "", problems: false };

/** Every word of the text has to be somewhere in the event. */
export function eventMatcher({ kinds, text, problems }: EventFilter): (event: EventRow) => boolean {
  const words = text.toLowerCase().split(/\s+/).filter(Boolean);
  return (event) => {
    if ((kinds.size > 0 && !kinds.has(event.kind)) || (problems && !isProblem(event))) return false;
    const all = `${event.text} ${event.detail} ${KINDS[event.kind].word}`.toLowerCase();
    return words.every((word) => all.includes(word));
  };
}

const two = (n: number, digits = 2): string => String(n).padStart(digits, "0");

/** "14:03:21", on the clock of this computer. */
export function wallClock(iso: string, milliseconds = false): string {
  const at = new Date(iso);
  return `${two(at.getHours())}:${two(at.getMinutes())}:${two(at.getSeconds())}${milliseconds ? `.${two(at.getMilliseconds(), 3)}` : ""}`;
}

const day = (iso: string): string => {
  const at = new Date(iso);
  return `${at.getFullYear()}-${two(at.getMonth() + 1)}-${two(at.getDate())}`;
};

export const sessionTime = (t: number | null): string => (t === null ? "" : `${t.toFixed(1)} s`);

/** For a message to somebody, or a file that is read by people. */
export const eventsAsText = (events: readonly EventRow[]): string =>
  events
    .map((e) => `${day(e.at)} ${wallClock(e.at, true)}  ${sessionTime(e.t).padStart(9)}  ${KINDS[e.kind].word.padEnd(10)}  ${isProblem(e) ? "! " : "  "}${e.text}${e.detail ? `: ${e.detail.replaceAll("\n", " ")}` : ""}\n`)
    .join("");

/** Always in quotes. A leading sign would make a formula of it in a spreadsheet, a leading blank does not. */
const quoted = (value: string): string => `"${(/^[=+\-@\t\r]/.test(value) ? ` ${value}` : value).replaceAll('"', '""')}"`;

/** For a spreadsheet. The mark at the beginning tells Excel that it is UTF-8. */
export const eventsAsCsv = (events: readonly EventRow[]): string =>
  `\ufefftime,session_s,kind,tone,event,detail\r\n${events
    .map((e) => [e.at, e.t ?? "", e.kind, e.tone, quoted(e.text), quoted(e.detail)].join(","))
    .join("\r\n")}\r\n`;

/** "ember-events-20260114-101500.csv" */
export const fileName = (extension: string, now = new Date().toISOString()): string =>
  `ember-events-${day(now).replaceAll("-", "")}-${wallClock(now).replaceAll(":", "")}.${extension}`;
