import { create } from "zustand";
import type { LinkInfo } from "../api/types";
import type { ServerLink } from "./connection";
import { heard, useLiveStore } from "./store";

/** "off": the program does not answer. The others are those of `LinkInfo.status`. */
export type LinkState = "off" | LinkInfo["status"];

export interface Liveness {
  state: LinkState;
  /** Seconds since the last frame, in steps of one, once that is long enough to matter. */
  age: number | null;
  /** The values on screen are old: they are dimmed. */
  stale: boolean;
  /** There are no values: they are not shown. */
  gone: boolean;
}

/** While the link is live the server speaks ten times a second. When it has said nothing for this long, s, nothing it said before is live. */
const SILENCE = 2;

interface Heard {
  server: ServerLink;
  link: Pick<LinkInfo, "status" | "age"> | null;
  /** Seconds since the server said anything, and since it spoke of the link. */
  silence: number;
  sinceLink: number;
}

/** How old what is on the screen is. */
export function livenessOf({ server, link, silence, sinceLink }: Heard): Liveness {
  if (server === "offline") return { state: "off", age: null, stale: false, gone: true };
  if (server === "connecting" || !link) return { state: "waiting", age: null, stale: false, gone: true };
  const { status } = link;
  if (status === "closed" || status === "waiting") return { state: status, age: null, stale: false, gone: true };
  const state = status === "live" && silence > SILENCE ? "stale" : status;
  if (state === "live") return { state, age: null, stale: false, gone: false };
  const age = Math.floor((link.age ?? 0) + sinceLink);
  return { state, age: Math.max(1, age), stale: state === "stale", gone: state === "lost" };
}

const NOTHING: Liveness = { state: "waiting", age: null, stale: false, gone: true };
const useStore = create<Liveness>(() => NOTHING);

/** Works it out again. Runs four times a second and with every change of the link. */
export function refreshLiveness(): void {
  const { server, state } = useLiveStore.getState();
  const now = performance.now();
  const next = livenessOf({ server, link: state?.link ?? null, silence: (now - heard.anything) / 1000, sinceLink: (now - heard.link) / 1000 });
  const before = useStore.getState();
  if (next.state !== before.state || next.age !== before.age || next.stale !== before.stale || next.gone !== before.gone) useStore.setState(next);
}

/** Called once by the shell. */
export function watchLiveness(): () => void {
  refreshLiveness();
  const timer = setInterval(refreshLiveness, 250);
  const stop = useLiveStore.subscribe((s, before) => {
    if (s.server !== before.server || s.state?.link !== before.state?.link) refreshLiveness();
  });
  return () => {
    clearInterval(timer);
    stop();
  };
}

/** Whether values are live, old or gone. Text with the class `live` follows it by itself, see styles/live.css. */
export const useStaleness = (): Liveness => useStore();

/** The same outside a component. */
export const liveness = (): Liveness => useStore.getState();
export const onLiveness = (listener: (now: Liveness, before: Liveness) => void): (() => void) => useStore.subscribe(listener);
