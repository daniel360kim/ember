import type { Tone } from "@studio/ui";
import type { Alert, Source } from "../api/types";
import type { LinkState } from "../live/liveness";

/** One word for every state of the link, its color, and what it means. */
export const LINK_WORDS: Record<LinkState, { word: string; tone: Tone; about: string }> = {
  off: { word: "Not running", tone: "danger", about: "The ground station program does not answer. Start it again; this page reconnects by itself." },
  closed: { word: "Not connected", tone: "neutral", about: "No flight computer is connected." },
  waiting: { word: "Waiting", tone: "warn", about: "The port is open, but nothing has arrived yet." },
  live: { word: "Live", tone: "ok", about: "Values are arriving." },
  stale: { word: "Stale", tone: "warn", about: "Nothing has arrived for more than a second. The values are the last ones." },
  lost: { word: "Lost", tone: "danger", about: "The port has gone. It is opened again as soon as it is back." },
};

/** The same for what is connected: values of a recording arrive too, but are not live. */
export const linkWords = (state: LinkState, source: Source | null | undefined) =>
  state === "live" && source === "replay" ? { ...LINK_WORDS.live, word: "Replay", about: "The values of a recording are arriving." } : LINK_WORDS[state];

/** The reason of the operating system as a sentence: "COM5 has been unplugged" gets its full stop. */
export const sentence = (text: string): string => (/[.?!]$/.test(text) ? text : `${text}.`);

/** A restart takes about two seconds; only a longer silence, s, is worth the room above the page. */
const SILENT = 5;

/** What is wrong with the connection itself, in the form of an alert of the station, which only speaks about the board. */
export function linkAlert(state: LinkState, age: number | null, error: string | null): Alert | null {
  const alert = (tone: Alert["tone"], title: string, detail: string): Alert => ({ id: "link", tone, title, detail });
  switch (state) {
    case "off":
      return alert("danger", "The ground station program is not running", "Start it again. This page reconnects by itself, and nothing that was recorded is lost.");
    case "lost":
      return alert("danger", "Connection lost", `${error ? `${sentence(error)} ` : ""}The port is opened again by itself as soon as it is back.`);
    case "stale":
      if ((age ?? 0) < SILENT) return null;
      return alert("warn", "The board has stopped answering", "The port is still open. Check the power of the board and the cable. If that does not help, switch the board off and on.");
    case "closed":
      return error ? alert("danger", "The flight computer cannot be opened", `${sentence(error)} It is tried again by itself.`) : null;
    default:
      return null;
  }
}
