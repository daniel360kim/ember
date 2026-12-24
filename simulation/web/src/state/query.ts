import { useCallback, useEffect, useState, useSyncExternalStore } from "react";
import { isAbort } from "../api/client";

/**
 * Data fetched from the server once and shared by every component that asks for the same
 * key. Results stay cached; `invalidate` fetches again what is on screen and forgets the
 * rest. Previous data stays visible while a refresh is under way.
 */
export interface Query<T> {
  data: T | null;
  error: Error | null;
  loading: boolean;
}

interface Entry {
  state: Query<unknown>;
  load: () => Promise<unknown>;
  promise: Promise<unknown> | null;
  listeners: Set<() => void>;
}

/** Entries nobody looks at are dropped, oldest first, once there are more than this. */
const KEEP = 30;
const cache = new Map<string, Entry>();
const IDLE: Query<never> = { data: null, error: null, loading: false };
/** What nobody has an answer to yet, and is asked for as soon as React has drawn the component. */
const STARTING: Query<never> = { data: null, error: null, loading: true };

function set(entry: Entry, state: Query<unknown>): void {
  entry.state = state;
  entry.listeners.forEach((notify) => notify());
}

function start(entry: Entry): Promise<unknown> {
  const promise = entry.load().then(
    (data) => {
      if (entry.promise === promise) set(entry, { data, error: null, loading: false });
      return data;
    },
    (error: Error) => {
      if (entry.promise === promise) {
        const { data } = entry.state;
        entry.promise = null;
        if (isAbort(error)) set(entry, data === null ? STARTING : { data, error: null, loading: false });
        else set(entry, { data, error, loading: false });
      }
      throw error;
    },
  );
  entry.promise = promise;
  set(entry, { ...entry.state, loading: true });
  promise.catch(() => {}); // reported through the state
  return promise;
}

function entryFor(key: string, load: () => Promise<unknown>): Entry {
  let entry = cache.get(key);
  if (entry) {
    entry.load = load;
    cache.delete(key); // re-inserted below as the most recently used
  } else {
    entry = { state: IDLE, load, promise: null, listeners: new Set() };
  }
  cache.set(key, entry);
  if (cache.size > KEEP) {
    for (const [k, e] of cache) {
      if (cache.size <= KEEP) break;
      if (e.listeners.size === 0 && e !== entry) cache.delete(k);
    }
  }
  return entry;
}

/** The same data outside a component. Joins a request that is already under way. */
export function fetchQuery<T>(key: string, load: () => Promise<T>): Promise<T> {
  const entry = entryFor(key, load);
  return (entry.promise ?? start(entry)) as Promise<T>;
}

/** Pass a null key while there is nothing to load yet. */
export function useQuery<T>(key: string | null, load: () => Promise<T>): Query<T> & { reload: () => void } {
  const subscribe = useCallback(
    (notify: () => void) => {
      if (key === null) return () => {};
      const entry = entryFor(key, load);
      entry.listeners.add(notify);
      if (!entry.promise) void start(entry);
      return () => entry.listeners.delete(notify);
    },
    // `load` is a new closure on every render; the key says when it is a different request.
    [key],
  );
  const state = useSyncExternalStore(subscribe, () => (key === null ? IDLE : (cache.get(key)?.state ?? STARTING))) as Query<T>;
  const reload = useCallback(() => {
    if (key !== null) invalidate(key);
  }, [key]);
  return { ...state, reload };
}

/** Keeps showing the last data of the same `owner` while other data are loading. */
export function useLasting<T, Q extends Query<T>>(query: Q & Query<T>, owner: string): Q {
  const [last, setLast] = useState<{ owner: string; data: T } | null>(null);
  if (query.data && (query.data !== last?.data || owner !== last.owner)) setLast({ owner, data: query.data });
  return { ...query, data: query.data ?? (last?.owner === owner ? last.data : null) };
}

/**
 * For a key that changes faster than the server can answer, as while somebody drags a slider. Asks for one thing at a
 * time, always for the newest, and keeps the last answer of the same `owner` meanwhile. `stale`: it answers an earlier key.
 *
 * With `patience`, a request for an earlier key is taken back when there is no answer within so many ms. That takes a `load`
 * that hands on the signal, and a server that minds it: any other would work on both.
 */
export function useInStep<T>(key: string | null, load: (signal: AbortSignal) => Promise<T>, owner: string, patience = Infinity): Query<T> & { stale: boolean; reload: () => void } {
  const [asked, ask] = useState(() => ({ key, load, owner, request: new AbortController() }));
  const query = useQuery(asked.key, () => asked.load(asked.request.signal));
  const { loading } = query;
  useEffect(() => {
    if (key === asked.key || (loading && patience === Infinity)) return;
    const next = () => ask({ key, load, owner, request: new AbortController() });
    if (!loading) return next();
    const timer = setTimeout(() => {
      asked.request.abort();
      next();
    }, patience);
    return () => clearTimeout(timer);
  }, [key, asked, loading, patience]);
  const { data, error, ...rest } = useLasting(query, asked.owner);
  const mine = key !== null && (asked.key === key || asked.owner === owner);
  return { ...rest, data: mine ? data : null, error: mine ? error : null, stale: key !== asked.key || loading };
}

/** Marks everything whose key starts with `prefix` as out of date. */
export function invalidate(prefix: string): void {
  for (const [key, entry] of cache) {
    if (!key.startsWith(prefix)) continue;
    if (entry.listeners.size > 0) void start(entry);
    else cache.delete(key);
  }
}

/** After the server comes back: try again whatever failed while it was away. */
export function retryFailed(): void {
  for (const entry of cache.values()) if (entry.state.error && entry.listeners.size > 0) void start(entry);
}
