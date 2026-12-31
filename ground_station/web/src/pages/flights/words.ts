import type { FlightInfo } from "@/api/types";

const clock = new Intl.DateTimeFormat("en-GB", { hour: "2-digit", minute: "2-digit" });
const day = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short" });
const dayAndYear = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short", year: "numeric" });

/** "Today, 23:58", "30 Dec, 23:58", "30 Dec 2025, 23:58". */
export function when(iso: string, now = new Date()): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "–";
  const today = date.toDateString() === now.toDateString();
  return `${today ? "Today" : (date.getFullYear() === now.getFullYear() ? day : dayAndYear).format(date)}, ${clock.format(date)}`;
}

/** The same within a sentence. */
export const whenInText = (iso: string): string => when(iso).replace("Today", "today");

export const kindOf = (flight: Pick<FlightInfo, "kind">): string => (flight.kind === "sd" ? "SD log" : "Recording");

/** Nothing in the file could be shown. The reason is in its problems. */
export const isUnreadable = (flight: FlightInfo): boolean => flight.phases.length === 0 && flight.problems.length > 0;

/** The server ends some of its reasons with a full stop and some not. */
export const full = (text: string): string => (/[.?]$/.test(text) ? text : `${text}.`);
