import { create } from "zustand";
import { decodeEmb1 } from "@studio/api/emb1";
import { FAST, SLOW, type AssistantEvent, type EventRow, type FastColumn, type FrameRow, type LiveEvent, type Rows, type SlowColumn, type State } from "../api/types";
import { useAssistantView } from "./assistant";
import { LiveConnection, type ServerLink } from "./connection";
import { SmoothClock } from "./clock";
import { Log } from "./log";
import { throttled } from "./pulse";
import { Table } from "./table";

interface LiveStore {
  server: ServerLink;
  /** What the station says, patched by top-level key. Null until it has said something. */
  state: State | null;
  /** Number of the session whose rows are in the tables. */
  session: number | null;
  /** Wall clock at which it began, ISO. */
  started: string | null;
}

/** Read it through the hooks in hooks.ts. */
export const useLiveStore = create<LiveStore>(() => ({ server: "connecting", state: null, session: null, started: null }));

/** Every sample since the connection was made. */
export const tables = { fast: new Table<FastColumn>(FAST), slow: new Table<SlowColumn>(SLOW) };
export const events = new Log<EventRow>(2000);
export const frames = new Log<FrameRow>(5000);
/** The moment that moving pictures show. */
export const clock = new SmoothClock();

/** When something was last heard, on the clock of `performance.now()`. */
export const heard = { anything: -Infinity, link: -Infinity };

function forgetRows(): void {
  tables.fast.clear();
  tables.slow.clear();
  clock.reset();
}

/** One JSON message of the feed. */
export function receive(event: LiveEvent): void {
  heard.anything = performance.now();
  switch (event.type) {
    case "state":
      if (event.state.link) heard.link = heard.anything;
      // The first one is whole.
      useLiveStore.setState((s) => ({ state: { ...s.state, ...event.state } as State }));
      break;
    case "session":
      forgetRows();
      useLiveStore.setState({ session: event.session, started: event.started });
      break;
    case "events":
      events.append(event.rows);
      break;
    case "frames":
      frames.append(event.rows);
      break;
    case "assistant":
      useAssistantView.getState().apply(event.event satisfies AssistantEvent);
      break;
  }
}

/** One binary message of the feed: rows of a table. */
export function receiveRows(buffer: ArrayBuffer): void {
  heard.anything = performance.now();
  const { header, arrays } = decodeEmb1<Rows>(buffer);
  if (header.session !== useLiveStore.getState().session) return; // left over from before
  const table = tables[header.table];
  table.append(arrays as Parameters<typeof table.append>[0]);
  if (header.table === "fast" && tables.fast.length) clock.arrived(tables.fast.column("t")!.at(-1)!, heard.anything);
}

const address = (): string => `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/live`;

let connection: LiveConnection | null = null;

/** Opens the feed for as long as the application runs. Called once by the shell. */
export function connectLive(): () => void {
  connection ??= new LiveConnection({
    url: address(),
    onEvent: receive,
    onRows: receiveRows,
    onLink: (server) => useLiveStore.setState({ server }),
  });
  const own = connection;
  own.start();
  const onVisible = () => document.visibilityState === "visible" && own.nudge();
  document.addEventListener("visibilitychange", onVisible);
  return () => {
    document.removeEventListener("visibilitychange", onVisible);
    own.stop();
  };
}

/** Raw frames flow only while somebody watches. */
export function watchFrames(): () => void {
  return connection?.watchFrames() ?? (() => {});
}

/** At most this often a nozzle that is dragged is told where to go. */
const JOGS_PER_SECOND = 25;

/** Moves the nozzle while something is dragged, deg, with the signs of `gimbal`. It is not acknowledged: end the drag with the command `jog`. */
export const jog = throttled((x: number, y: number) => connection?.send({ jog: [x, y] }), 1000 / JOGS_PER_SECOND);
