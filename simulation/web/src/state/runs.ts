import { useEffect, useMemo, useRef } from "react";
import { create } from "zustand";
import { api, errorMessage } from "../api/client";
import { LiveConnection, type LinkState } from "../api/live";
import type { LiveEvent, LogRow, MetricsRow, Rows, RunDetail, RunInfo, RunKind, RunStatus } from "../api/types";
import { MetricsTable } from "./metrics";
import { fetchQuery, invalidate, retryFailed, useLasting, useQuery, type Query } from "./query";

/** What arrives while a run is being watched. */
interface Streams {
  metrics: MetricsRow[];
  log: LogRow[];
  /** Training iterations with a recorded rollout. */
  snapshots: number[];
  loaded: boolean;
}

interface RunsState {
  /** Newest first. */
  runs: RunInfo[];
  loaded: boolean;
  error: string | null;
  link: LinkState;
  streams: Record<string, Streams>;
}

const EMPTY: Streams = { metrics: [], log: [], snapshots: [], loaded: false };

export const useRunsStore = create<RunsState>(() => ({ runs: [], loaded: false, error: null, link: "connecting", streams: {} }));

export const isActive = (run: RunInfo): boolean => run.status === "queued" || run.status === "running" || run.status === "stopping";

// --- run list ------------------------------------------------------------------------

/** Replaces or inserts one run, keeping newest first. */
export function upsertRun(runs: RunInfo[], info: RunInfo): RunInfo[] {
  const index = runs.findIndex((r) => r.id === info.id);
  if (index >= 0) return runs.map((r, i) => (i === index ? info : r));
  const at = runs.findIndex((r) => r.created < info.created);
  return at < 0 ? [...runs, info] : [...runs.slice(0, at), info, ...runs.slice(at)];
}

export async function refreshRuns(): Promise<void> {
  const before = useRunsStore.getState().runs;
  try {
    const listed = await api.runs.list();
    // Whatever changed here in the meantime came as a live update, which is newer than the answer.
    const { runs } = useRunsStore.getState();
    const updated = runs.filter((r) => !before.includes(r));
    const removed = new Set(before.map((r) => r.id).filter((id) => !runs.some((r) => r.id === id)));
    useRunsStore.setState({ runs: updated.reduce(upsertRun, listed.filter((r) => !removed.has(r.id))), loaded: true, error: null });
  } catch (error) {
    useRunsStore.setState({ error: errorMessage(error) });
  }
}

type FinishListener = (run: RunInfo, before: RunStatus) => void;
const finishListeners = new Set<FinishListener>();

/** Runs that somebody waits for with `hasEnded`. */
const awaited = new Set<string>();

/** Called when a run this browser saw running reaches its end, unless a page waits for it and shows it anyway. */
export function onRunFinished(listener: FinishListener): () => void {
  finishListeners.add(listener);
  return () => finishListeners.delete(listener);
}

function applyRun(info: RunInfo): void {
  const before = useRunsStore.getState().runs.find((r) => r.id === info.id);
  const expected = awaited.has(info.id); // no longer so once those who wait have heard of it
  useRunsStore.setState((s) => ({ runs: upsertRun(s.runs, info) }));
  if (before && before.status !== info.status) {
    invalidate(`run:${info.id}`); // checkpoints and artifacts may have appeared
    if (isActive(before) && !isActive(info) && !expected) finishListeners.forEach((listener) => listener(info, before.status));
  }
}

function applyRemoved(id: string): void {
  useRunsStore.setState((s) => {
    const { [id]: _, ...streams } = s.streams;
    return { runs: s.runs.filter((r) => r.id !== id), streams };
  });
}

/** Resolves as soon as a run has ended, to true, or to false after `patience` ms or when the signal comes. */
export function hasEnded(id: string, patience: number, signal: AbortSignal): Promise<boolean> {
  if (signal.aborted) return Promise.resolve(false);
  return new Promise((resolve) => {
    const look = () => {
      const run = useRunsStore.getState().runs.find((r) => r.id === id);
      if (run && !isActive(run)) answer(true);
    };
    const giveUp = () => answer(false);
    const answer = (over: boolean) => {
      stop();
      clearTimeout(timer);
      signal.removeEventListener("abort", giveUp);
      awaited.delete(id);
      resolve(over);
    };
    const stop = useRunsStore.subscribe(look);
    const timer = setTimeout(giveUp, patience);
    signal.addEventListener("abort", giveUp);
    awaited.add(id);
    look();
  });
}

// --- streams ----------------------------------------------------------------------------

/**
 * Appends a slice of an append-only file. Rows already present are skipped; when rows are
 * missing in between, for example after a lost connection, the result is null and the
 * caller has to ask for them.
 */
export function appendRows<T>(have: T[], { rows, next }: Rows<T>): T[] | null {
  const start = next - rows.length;
  if (start > have.length) return null;
  const fresh = rows.slice(have.length - start);
  return fresh.length ? [...have, ...fresh] : have;
}

function patchStreams(id: string, change: (s: Streams) => Partial<Streams>): void {
  useRunsStore.setState((s) => {
    const streams = s.streams[id] ?? EMPTY;
    return { streams: { ...s.streams, [id]: { ...streams, ...change(streams) } } };
  });
}

async function fetchMissing(id: string): Promise<void> {
  const have = useRunsStore.getState().streams[id] ?? EMPTY;
  const [metrics, log, detail] = await Promise.all([
    api.runs.metrics(id, have.metrics.length),
    api.runs.log(id, have.log.length),
    fetchQuery(`run:${id}`, () => api.runs.get(id)),
  ]);
  patchStreams(id, (s) => ({
    metrics: appendRows(s.metrics, metrics) ?? s.metrics,
    log: appendRows(s.log, log) ?? s.log,
    snapshots: mergeSnapshots(s.snapshots, detail.snapshots),
  }));
}

/** Requests under way. `again`: rows were reported meanwhile that the answer may lack. */
const catchingUp = new Map<string, { again: boolean }>();

async function catchUp(id: string): Promise<void> {
  const running = catchingUp.get(id);
  if (running) {
    running.again = true;
    return;
  }
  const request = { again: true };
  catchingUp.set(id, request);
  try {
    while (request.again) {
      request.again = false;
      await fetchMissing(id);
    }
  } catch {
    // Shown by useRun, which loads the same run. The next event or reconnection tries again.
  } finally {
    catchingUp.delete(id);
    patchStreams(id, () => ({ loaded: true }));
  }
}

const mergeSnapshots = (a: number[], b: number[]): number[] => [...new Set([...a, ...b])].sort((x, y) => x - y);

function applyRows(event: Extract<LiveEvent, { type: "metrics" | "log" }>): void {
  const streams = useRunsStore.getState().streams[event.id] ?? EMPTY;
  const rows = event.type === "metrics" ? appendRows(streams.metrics, event) : appendRows(streams.log, event);
  if (rows) patchStreams(event.id, () => ({ [event.type]: rows }));
  else void catchUp(event.id);
}

// --- live connection ----------------------------------------------------------------------

function applyEvent(event: LiveEvent): void {
  switch (event.type) {
    case "run":
      return applyRun(event.info);
    case "removed":
      return applyRemoved(event.id);
    case "metrics":
    case "log":
      return applyRows(event);
    case "snapshot":
      return patchStreams(event.id, (s) => ({ snapshots: mergeSnapshots(s.snapshots, [event.iteration]) }));
  }
}

let connection: LiveConnection | undefined;

function live(): LiveConnection {
  connection ??= new LiveConnection({
    url: `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/ws`,
    onEvent: applyEvent,
    onLink: (link) => {
      useRunsStore.setState({ link });
      if (link !== "open") return;
      void refreshRuns();
      retryFailed();
      invalidate("run:");
      for (const id of live().watched) void catchUp(id);
    },
  });
  return connection;
}

/** Called once by the application shell. */
export function connectRuns(): () => void {
  live().start();
  const nudge = () => document.visibilityState === "visible" && live().nudge();
  document.addEventListener("visibilitychange", nudge);
  return () => {
    document.removeEventListener("visibilitychange", nudge);
    live().stop();
  };
}

function watch(id: string): () => void {
  void catchUp(id);
  return live().watch(id);
}

function useStreams(id: string | null): Streams {
  useEffect(() => (id === null ? undefined : watch(id)), [id]);
  return useRunsStore((s) => (id === null ? EMPTY : (s.streams[id] ?? EMPTY)));
}

// --- hooks ------------------------------------------------------------------------------------

/** All runs, newest first, optionally of one kind. */
export function useRuns(kind?: RunKind): RunInfo[] {
  const runs = useRunsStore((s) => s.runs);
  return useMemo(() => (kind ? runs.filter((r) => r.kind === kind) : runs), [runs, kind]);
}

export interface RunView {
  info: RunInfo | null;
  /** Configuration, checkpoints and artifacts; refreshed when the status changes. */
  detail: RunDetail | null;
  error: Error | null;
}

/** One run, live. */
export function useRun(id: string | null): RunView {
  const info = useRunsStore((s) => s.runs.find((r) => r.id === id) ?? null);
  const { data, error } = useQuery(id && `run:${id}`, () => api.runs.get(id!));
  return { info: info ?? data?.info ?? null, detail: data, error };
}

/** Metrics of a run, growing while it is on screen. */
export function useMetrics(id: string | null): { table: MetricsTable; loaded: boolean } {
  const { metrics, loaded } = useStreams(id);
  return { table: useMemo(() => new MetricsTable(metrics), [metrics]), loaded };
}

export function useRunLog(id: string | null): { rows: LogRow[]; loaded: boolean } {
  const { log, loaded } = useStreams(id);
  return { rows: log, loaded };
}

/** Iterations with a recorded rollout, ascending. */
export function useSnapshotList(id: string | null): number[] {
  return useStreams(id).snapshots;
}

/** ms between looks at a result to which a run is still adding. */
const PACE = 1500;

/** A result of a run that appears while it is at work: loaded again when the run reports progress, not too often. */
export function useGrowing<T>(key: string, run: RunInfo, load: () => Promise<T>): Query<T> {
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);
  const news = `${run.status} ${run.progress}`;
  const seen = useRef(news);
  useEffect(() => {
    if (seen.current === news) return;
    seen.current = news;
    timer.current ??= setTimeout(() => {
      timer.current = undefined;
      invalidate(key);
    }, isActive(run) ? PACE : 0);
  }, [news, key]);
  useEffect(() => () => clearTimeout(timer.current), []);
  return useLasting(useQuery(key, load), run.id);
}
